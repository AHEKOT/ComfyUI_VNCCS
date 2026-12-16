"""ComfyUI Ideogram 4.6 Snapback with transparency support."""

import torch
import torch.nn.functional as F


def _premultiply(image):
    return torch.cat((image[..., :3] * image[..., 3:], image[..., 3:]), -1)


def _unpremultiply(image):
    alpha = image[..., 3:]
    return torch.cat((image[..., :3] / torch.where(alpha > 0, alpha, 1.0), alpha), -1)


def _mask_batch(mask, image, name):
    if mask.ndim == 2:
        mask = mask.unsqueeze(0)
    if mask.ndim != 3 or mask.shape[0] not in (1, image.shape[0]) or not mask.numel():
        raise ValueError(f"Provide one {name} or one per edited image.")
    mask = mask.to(image).clamp(0, 1)
    if mask.shape[-2:] != image.shape[1:3]:
        mask = F.interpolate(mask[:, None], size=image.shape[1:3], mode="nearest")[:, 0]
    return mask[..., None]


def _with_transparency(image, mask, name):
    if mask is None:
        return image
    # ComfyUI Load Image returns transparency, the inverse of opacity.
    alpha = 1 - _mask_batch(mask, image, name)
    return torch.cat((image[..., :3], alpha.expand_as(image[..., :1])), dim=-1)


def snapback(image, reference, mask, change_threshold, blur, feather, shade_match):
    import scipy.ndimage
    from kornia.color import lab_to_rgb, rgb_to_lab
    from kornia.filters import gaussian_blur2d

    # Ideogram's diff snapback: [H, W, 3] images in 0..1, change_threshold on the 0..255 scale
    rgba = image.shape[-1] == 4
    if rgba:
        # Ignore hidden colors and count changes in coverage.
        src, dst = _premultiply(reference), _premultiply(image)
        delta = (dst - src).abs()
        diff = torch.maximum(delta[..., :3].mean(-1), delta[..., 3])[None, None] * 255
    else:
        diff = (image - reference).abs().mean(-1)[None, None] * 255
    if blur > 0:
        k = int(round(blur * 8 + 1)) | 1  # the kernel size OpenCV picks for a float sigma
        diff = gaussian_blur2d(diff, (k, k), (blur, blur), border_type="reflect")
    core = diff[0, 0] >= change_threshold
    if mask is not None:
        core |= mask > 0.5
    if not core.any():
        return reference
    dist = torch.from_numpy(scipy.ndimage.distance_transform_edt((~core).cpu().numpy())).to(image)
    if feather > 0:
        a = (1.0 - dist / feather).clamp(0.0, 1.0)
        a = a * a * (3 - 2 * a)
    else:
        a = core.to(image.dtype)
    if shade_match:
        ring = (dist > 0) & (dist <= max(round(feather), 1))
        if rgba:
            ring &= (reference[..., 3] > 0) & (image[..., 3] > 0)
        if ring.sum() > 50:
            lab = rgb_to_lab(image[..., :3].movedim(-1, 0)[None])
            shift = (rgb_to_lab(reference[..., :3].movedim(-1, 0)[None]) - lab)[0][:, ring].mean(-1)
            rgb = lab_to_rgb(lab + shift[None, :, None, None])[0].movedim(0, -1)
            image = torch.cat((rgb, image[..., 3:]), -1) if rgba else rgb
            if rgba:
                dst = _premultiply(image)
    if rgba:
        weight = a[..., None]
        mixed = _unpremultiply(torch.lerp(src, dst, weight))
        return torch.where(weight == 0, reference, torch.where(weight == 1, image, mixed))
    return torch.lerp(reference, image, a[..., None])


class VNCCSSnapback:
    CATEGORY = "VNCCS"
    FUNCTION = "snapback"
    RETURN_TYPES = ("IMAGE",)

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE", {"tooltip": "The decoded edit."}),
                "reference": ("IMAGE", {"tooltip": "The image being edited (the first reference)."}),
                "change_threshold": ("FLOAT", {"default": 12.0, "min": 0.0, "max": 255.0, "step": 0.5}),
                "blur": ("FLOAT", {"default": 16.0, "min": 0.0, "max": 64.0, "step": 0.5}),
                "feather": ("FLOAT", {"default": 32.0, "min": 0.0, "max": 512.0, "step": 1.0}),
                "shade_match": ("BOOLEAN", {"default": False}),
            },
            "optional": {
                "mask": ("MASK", {"tooltip": "Areas that always keep the edited pixels."}),
                "image_mask": ("MASK", {"tooltip": "Transparency from Load Image for the edit. White is transparent."}),
                "reference_mask": ("MASK", {"tooltip": "Transparency from Load Image for the reference. White is transparent."}),
            },
        }

    def snapback(self, image, reference, change_threshold, blur, feather, shade_match,
                 mask=None, image_mask=None, reference_mask=None):
        image = _with_transparency(image, image_mask, "image_mask")
        reference = _with_transparency(reference, reference_mask, "reference_mask")
        h, w = reference.shape[1:3]
        if image.shape[1:3] == (h // 32 * 32, w // 32 * 32) != (h, w):
            # generated on the 32 px reference grid: back to the reference size, as Ideogram does before snapback
            if image.shape[-1] == 4:
                image = _premultiply(image)
            image = F.interpolate(image.movedim(-1, 1), size=(h, w), mode="bicubic").movedim(1, -1).clamp(0.0, 1.0)
            if image.shape[-1] == 4:
                image = _unpremultiply(image).clamp(0.0, 1.0)
        if image.shape[1:3] != (h, w):
            return (image,)
        if mask is not None:
            mask = mask.reshape(-1, *mask.shape[-2:]).to(image.device)
            if mask.shape[-2:] != image.shape[1:3]:
                mask = F.interpolate(mask[:, None], size=image.shape[1:3], mode="nearest")[:, 0]
        reference = reference[0].to(image)
        if image.shape[-1] == 3 and reference.shape[-1] == 4:
            # RGB edits carry no replacement alpha.
            image = torch.cat((image, reference[..., 3:].expand_as(image[..., :1])), -1)
        elif image.shape[-1] == 4 and reference.shape[-1] == 3:
            reference = F.pad(reference, (0, 1), value=1.0)
        out = [snapback(image[i], reference, None if mask is None else mask[min(i, mask.shape[0] - 1)], change_threshold, blur, feather, shade_match)
               for i in range(image.shape[0])]
        return (torch.stack(out),)


NODE_CLASS_MAPPINGS = {"VNCCSSnapback": VNCCSSnapback}
NODE_DISPLAY_NAME_MAPPINGS = {"VNCCSSnapback": "VNCCS Snapback"}
