import os
import shutil
import torch


class H3DumpModel:
    """Dump a loaded MODEL's underlying state_dict to a file under ComfyUI's output dir.

    The orchestrator turns files written into the output directory into downloadable blobs,
    so this is how a raw checkpoint/UNet gets out of a customComfy run.
    """

    CATEGORY = "H3/Utils"
    FUNCTION = "dump"
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("dumped_path",)

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "filename_prefix": ("STRING", {"default": "h3dump"}),
            },
        }

    def dump(self, model, filename_prefix="h3dump"):
        import folder_paths

        out_dir = folder_paths.get_output_directory()
        os.makedirs(out_dir, exist_ok=True)
        dest = os.path.join(out_dir, filename_prefix + ".safetensors")

        # Prefer the on-disk source file the loader read from: byte-identical to the original.
        src = getattr(model, "model_path", None) or getattr(model, "path", None)
        if src and os.path.isfile(src):
            shutil.copyfile(src, dest)
            return (dest,)

        # Fallback: serialize the loaded weights through safetensors.
        sd = model.model_state_dict() if hasattr(model, "model_state_dict") else model.state_dict()
        try:
            from safetensors.torch import save_file

            save_file({k: v.cpu() for k, v in sd.items()}, dest)
        except Exception:
            torch.save(sd, dest)
        return (dest,)


NODE_CLASS_MAPPINGS = {
    "H3DumpModel": H3DumpModel,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "H3DumpModel": "H3 Dump Model",
}
