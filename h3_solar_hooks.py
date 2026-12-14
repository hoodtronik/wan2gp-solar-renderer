"""Early hook for the SolarRenderer plugin, registered as a WanGP "model handler" with no model types.

Model handlers are imported in every mode (GUI, --deepy-server,
in-process API), plugin.py only in GUI mode. Importing this module installs the pipeline wrap everywhere.
"""
import os

try:
    from . import solar
except Exception as error:  # a broken plugin file must never stop WanGP from starting
    solar = None
    print(f"[H3 SolarRenderer] failed to import: {error!r}")

REF_ARCHITECTURES = ("minimax_h3_ref2va", "minimax_h3_ref2va_pruned")
PROFILES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "profiles")
SETTING = {
    "id": "solar_renderer",
    "name": "SolarRenderer",
    "label": "SolarRenderer: selecting its LoRAs turns it on by itself; type on to force it. Lays the V control video over the target frame for frame (six-part prompt)",
    "type": "text",
    "default": "",
}
DEEPY_NOTE = (" SolarRenderer plugin: to render a structure video (grey box, depth, skeletons, segmentation) frame for frame, select the LoRAs "
              "solarrenderer_4step_lora and solarrenderer_control_lora (selecting them turns the mode on), video_prompt_type V, the structure as video_guide, "
              "the look as image_start (image_prompt_type S), 158 frames at 1344x768. The prompt names <Video 1> = structure and <Video 2> = first frame. "
              "It generates no usable sound; add audio afterwards.")


def _with_setting(model_def):
    if not isinstance(model_def, dict):
        return model_def
    settings = list(model_def.get("custom_settings") or [])
    if not any(isinstance(s, dict) and s.get("id") == solar.SETTING_ID for s in settings):
        model_def["custom_settings"] = settings + [dict(SETTING)]
    if isinstance(model_def.get("deepy_infos"), str) and solar.SETTING_ID not in model_def["deepy_infos"]:
        model_def["deepy_infos"] += DEEPY_NOTE
    return model_def


# CLAUDE-NOTE (2026-11-09, Ilyas: "never ever ever render fast h3 at 1080p until they fix whatever this issue is"): FastH3 Omni's VSA sparse
# attention breaks into horizontal row/line artifacts above its 1344x768 training size (learnings/h3.md 11-05: 6%/3% of frames at 1080, 0% at
# 768). This guard rejects any FastH3 job whose resolution has more pixels than 1344x768, inside WanGP, so Deepy, the DR runner, Showrunner and
# every script are covered. Installed BEFORE the Solar pipeline check so it holds even if SolarRenderer disables itself after a WanGP update.
# Override ONLY to re-test whether upstream fixed it: env H3_ALLOW_FASTH3_ABOVE_768=1 (Ilyas must ask for that test).
FASTH3_MAX_PIXELS = 1344 * 768


def fasth3_size_error(model_def, inputs):
    if not (isinstance(model_def, dict) and model_def.get("fasth3")) or os.environ.get("H3_ALLOW_FASTH3_ABOVE_768") == "1":
        return None
    try:
        width, height = map(int, str(inputs.get("resolution", "")).lower().split("x"))
    except ValueError:
        return None
    if width * height > FASTH3_MAX_PIXELS:
        return (f"FastH3 Omni is blocked at {width}x{height}: above its 1344x768 training size it renders horizontal line artifacts "
                "(house rule, Ilyas 2026-11-09). Use 1344x768 (or the 480p draft size), then upscale if needed.")
    return None


def _install_fasth3_guard(family):
    original = getattr(family, "validate_generative_settings", None)
    if original is None or getattr(original, "_fasth3_guard", False):
        return
    def validate_generative_settings(base_model_type, model_def, inputs):
        return fasth3_size_error(model_def, inputs) or original(base_model_type, model_def, inputs)
    validate_generative_settings._fasth3_guard = True
    family.validate_generative_settings = staticmethod(validate_generative_settings)
    print("[H3 SolarRenderer] FastH3 size guard active (max 1344x768)")


# CLAUDE-NOTE (2026-12-14): read by Wan2GPHelper scripts/wangp_update.py, so a WanGP update that breaks this plugin fails preflight.
STATUS = {"active": False, "problems": []}


def activate():
    from models.minimax_h3 import minimax_h3_handler as handler
    from models.minimax_h3.pipeline import MiniMaxH3Pipeline

    _install_fasth3_guard(handler.family_handler)
    problems = solar.install(MiniMaxH3Pipeline)
    if problems:
        print("[H3 SolarRenderer] DISABLED, WanGP's H3 pipeline changed: " + "; ".join(problems))
        STATUS["problems"] = list(problems)
        return
    family = handler.family_handler
    original = family.query_model_def
    if not getattr(original, "_h3_solar", False):
        def query_model_def(base_model_type, model_def):
            result = original(base_model_type, model_def)
            if base_model_type not in REF_ARCHITECTURES:
                return result
            # wgp.py forces FastH3 Omni to one phase through these flags, but pipeline.py has PDD phase-2 code. This offers the option only; FastH3 still defaults to one phase.
            if isinstance(result, dict) and isinstance(model_def, dict) and model_def.get("fasth3"):
                result.update({"guidance_max_phases": 2, "lock_guidance_phases": False, "visible_phases": 2, "inference_steps2": True, "lora_multiplier_phases": 2})
            # CLAUDE-NOTE: this handler has zero model types, so WanGP never attaches this plugin's profiles root to H3 and the
            # profiles stay out of the GUI list (found by the 2026-11-04 GUI test). An absolute profiles_dir entry is supported by wgp.py.
            if isinstance(result, dict) and isinstance(model_def, dict):
                folder = os.path.join(PROFILES, "minimax_h3_fasth3" if model_def.get("fasth3") else "minimax_h3_ref2va")
                dirs = result.get("profiles_dir") or []
                dirs = [dirs] if isinstance(dirs, str) else list(dirs)
                if folder not in dirs:
                    result["profiles_dir"] = dirs + [folder]
            return _with_setting(result)

        query_model_def._h3_solar = True
        family.query_model_def = staticmethod(query_model_def)
    STATUS["active"] = True
    print("[H3 SolarRenderer] active")


class family_handler:
    """WanGP model-handler contract with zero model types; it exists only so this module gets imported early."""

    @staticmethod
    def query_supported_types():
        return []

    @staticmethod
    def query_family_maps():
        return {}, {}

    @staticmethod
    def query_family_infos():
        return {}


try:
    if solar is not None:
        activate()
except Exception as error:  # never break WanGP startup
    STATUS["problems"].append(repr(error))
    print(f"[H3 SolarRenderer] failed to activate: {error!r}")
