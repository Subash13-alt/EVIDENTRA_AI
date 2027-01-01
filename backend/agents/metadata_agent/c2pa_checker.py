"""C2PA Content Credentials verification using official c2pa-python (c2pa-rs SDK).

Standardized statuses returned (strictly one of four):
- VERIFIED:    C2PA manifest present and cryptographically intact (signature & hashes valid).
               Certificate trust is reported separately as TRUSTED vs UNTRUSTED_OR_SELF_SIGNED.
               NOTE: VERIFIED proves integrity since signing — NOT that a file is genuine/non-AI
               (a VERIFIED manifest may even explicitly assert AI-generated content).
- INVALID:     C2PA manifest present, but signature, hash, or manifest validation failed.
- MISSING:     No embedded C2PA manifest found (NEVER proof of AI generation or forgery).
- UNAVAILABLE: Verification could not run (unsupported format, missing library, or runtime error).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

AUTHENTICITY_CAVEAT = (
    "C2PA status reflects manifest signature integrity only. Missing credentials do NOT prove "
    "AI generation, manipulation, or forgery; verified credentials alone do NOT guarantee scene authenticity."
)

AI_SOURCE_TYPE_KEYWORDS = (
    "trainedalgorithmicmedia",
    "compositewithtrainedalgorithmicmedia",
    "algorithmicmedia",
    "algorithmicenhancements",
    "virtualrecording",
)


def _format_claim_generator(active: Dict[str, Any]) -> Tuple[Optional[str], Optional[str]]:
    """Extract (raw_generator_str, friendly_application_name) from a C2PA manifest."""
    cgi = active.get("claim_generator_info")
    cg_raw = active.get("claim_generator")
    if isinstance(cgi, list) and cgi:
        names = []
        for entry in cgi:
            if isinstance(entry, dict):
                nm = str(entry.get("name") or "").strip()
                ver = str(entry.get("version") or "").strip()
                if nm:
                    names.append(f"{nm} {ver}".strip() if ver else nm)
        if names:
            return ", ".join(names), names[0]
    if isinstance(cgi, dict) and cgi.get("name"):
        nm = str(cgi.get("name")).strip()
        ver = str(cgi.get("version") or "").strip()
        full = f"{nm} {ver}".strip() if ver else nm
        return full, nm
    if isinstance(cg_raw, str) and cg_raw.strip():
        return cg_raw.strip(), cg_raw.strip().split()[0]
    return None, None


def _extract_assertions_and_actions(active: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], Dict[str, Any], List[str]]:
    """Extract creation/editing actions, CreativeWork metadata, and AI digitalSourceType assertions."""
    actions_out: List[Dict[str, Any]] = []
    creative_work: Dict[str, Any] = {}
    ai_source_types: List[str] = []

    for assertion in active.get("assertions") or []:
        if not isinstance(assertion, dict):
            continue
        label = str(assertion.get("label") or "")
        data = assertion.get("data")
        if label.startswith("c2pa.actions") and isinstance(data, dict):
            for act in data.get("actions") or []:
                if not isinstance(act, dict):
                    continue
                sw_agent = act.get("softwareAgent")
                if isinstance(sw_agent, dict):
                    sw_agent_str = f"{sw_agent.get('name', '')} {sw_agent.get('version', '')}".strip() or None
                else:
                    sw_agent_str = str(sw_agent).strip() if sw_agent else None
                dst = act.get("digitalSourceType")
                dst_str = str(dst).strip() if dst else None
                if dst_str and any(k in dst_str.lower() for k in AI_SOURCE_TYPE_KEYWORDS):
                    if dst_str not in ai_source_types:
                        ai_source_types.append(dst_str)
                actions_out.append(
                    {
                        "action": str(act.get("action") or "unknown"),
                        "when": act.get("when"),
                        "software_agent": sw_agent_str,
                        "digital_source_type": dst_str,
                    }
                )
        elif label == "stds.schema-org.CreativeWork" and isinstance(data, dict):
            for key in ("author", "name", "producer", "dateCreated", "datePublished"):
                if data.get(key) is not None:
                    creative_work[key] = data.get(key)

    return actions_out, creative_work, ai_source_types


def _extract_ingredients(active: Dict[str, Any]) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    for ing in active.get("ingredients") or []:
        if not isinstance(ing, dict):
            continue
        items.append(
            {
                "title": ing.get("title"),
                "format": ing.get("format"),
                "relationship": ing.get("relationship"),
                "instance_id": ing.get("instance_id"),
                "active_manifest": ing.get("active_manifest"),
            }
        )
    return items


def _collect_validation_entries(parsed: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Return (failures, informational) across c2pa-rs validation_results and validation_status."""
    failures: List[Dict[str, Any]] = []
    informational: List[Dict[str, Any]] = []

    vr = parsed.get("validation_results")
    if isinstance(vr, dict):
        am_res = vr.get("activeManifest") or {}
        if isinstance(am_res, dict):
            for f in am_res.get("failure") or []:
                if isinstance(f, dict) and f.get("code"):
                    failures.append(f)
            for info in am_res.get("informational") or []:
                if isinstance(info, dict) and info.get("code"):
                    informational.append(info)
        # Include ingredient manifest failures if present
        for ing_res in vr.get("ingredientDeltas") or []:
            if isinstance(ing_res, dict):
                for f in ing_res.get("validationDeltas", {}).get("failure") or []:
                    if isinstance(f, dict) and f.get("code"):
                        failures.append(f)

    if not failures:
        vs = parsed.get("validation_status")
        if isinstance(vs, list):
            for e in vs:
                if isinstance(e, dict) and e.get("code"):
                    failures.append(e)
    return failures, informational


def _is_untrusted_only_failure(code: str) -> bool:
    low = (code or "").lower()
    return (
        "signingcredential.untrusted" in low
        or "signingcredential.ocsp" in low
        or "signingcredential.expired" in low and "mismatch" not in low
        or ("untrusted" in low and "signature" not in low and "hash" not in low and "mismatch" not in low)
    )


def inspect_c2pa_credentials(path: Path) -> Tuple[str, Dict[str, Any]]:
    """Inspect C2PA Content Credentials using official c2pa-python.

    Returns (status, details) where status is strictly one of:
    VERIFIED | INVALID | MISSING | UNAVAILABLE
    """
    ext = path.suffix.lower()
    lib_ver: Optional[str] = None
    sdk_ver: Optional[str] = None

    try:
        import importlib.metadata
        import c2pa  # type: ignore

        try:
            lib_ver = importlib.metadata.version("c2pa-python")
        except Exception:
            lib_ver = None
        try:
            sdk_ver = str(c2pa.sdk_version()) if hasattr(c2pa, "sdk_version") else None
        except Exception:
            sdk_ver = None

        try:
            with c2pa.Reader(str(path)) as reader:
                manifest_raw = reader.json()
        except AttributeError:
            reader = c2pa.Reader.from_file(str(path))
            manifest_raw = reader.json()

        parsed: Dict[str, Any] = {}
        try:
            parsed = json.loads(manifest_raw) if isinstance(manifest_raw, str) else dict(manifest_raw)
        except Exception as parse_exc:
            return "INVALID", {
                "status": "INVALID",
                "manifest_present": True,
                "signature_valid": False,
                "certificate_trust": "INVALID",
                "library": "c2pa-python",
                "library_version": lib_ver,
                "sdk_version": sdk_ver,
                "reason": f"Embedded C2PA manifest could not be parsed as valid JSON: {parse_exc}",
                "authenticity_caveat": AUTHENTICITY_CAVEAT,
            }

        manifests = parsed.get("manifests") or {}
        active_label = parsed.get("active_manifest")
        active = manifests.get(active_label, {}) if active_label else {}

        if not active_label and not manifests:
            return "MISSING", {
                "status": "MISSING",
                "manifest_present": False,
                "signature_valid": None,
                "certificate_trust": None,
                "library": "c2pa-python",
                "library_version": lib_ver,
                "sdk_version": sdk_ver,
                "reason": "No C2PA Content Credentials manifest embedded in file.",
                "authenticity_caveat": AUTHENTICITY_CAVEAT,
            }

        failures, informational = _collect_validation_entries(parsed)
        hard_failures = [f for f in failures if not _is_untrusted_only_failure(str(f.get("code", "")))]
        trust_notes = [f for f in failures if _is_untrusted_only_failure(str(f.get("code", "")))]
        val_state = str(parsed.get("validation_state") or "").strip()
        val_state_low = val_state.lower()

        cg_raw, app_name = _format_claim_generator(active)
        sig_info = active.get("signature_info") or {}
        actions, creative_work, ai_source_types = _extract_assertions_and_actions(active)
        ingredients = _extract_ingredients(active)

        base_details: Dict[str, Any] = {
            "manifest_present": True,
            "library": "c2pa-python",
            "library_version": lib_ver,
            "sdk_version": sdk_ver,
            "active_manifest": active_label,
            "manifest_count": len(manifests),
            "title": active.get("title"),
            "format": active.get("format"),
            "instance_id": active.get("instance_id"),
            "claim_generator": cg_raw,
            "application": app_name,
            "signature_info": {
                "alg": sig_info.get("alg"),
                "issuer": sig_info.get("issuer"),
                "common_name": sig_info.get("common_name"),
                "time": sig_info.get("time"),
                "cert_serial_number": sig_info.get("cert_serial_number"),
            }
            if isinstance(sig_info, dict) and sig_info
            else None,
            "actions": actions,
            "creative_work": creative_work or None,
            "ingredients": ingredients,
            "ai_generative_assertion": bool(ai_source_types),
            "ai_source_types": ai_source_types,
            "validation_state": val_state or None,
            "validation_errors": hard_failures,
            "validation_notes": trust_notes,
            "informational_notes": informational,
            "authenticity_caveat": AUTHENTICITY_CAVEAT,
        }

        if hard_failures or val_state_low == "invalid":
            err_codes = ", ".join(str(f.get("code")) for f in hard_failures[:4]) or "validation_state=Invalid"
            base_details["status"] = "INVALID"
            base_details["signature_valid"] = False
            base_details["certificate_trust"] = "INVALID"
            base_details["reason"] = (
                f"C2PA manifest present, but signature/integrity validation failed ({err_codes})."
            )
            return "INVALID", base_details

        # Cryptographically valid manifest (distinguish trusted CA vs untrusted/test CA cleanly)
        if trust_notes:
            cert_trust = "UNTRUSTED_OR_SELF_SIGNED"
            reason = (
                "C2PA manifest signature and asset hashes are cryptographically intact, "
                "though the signing certificate is untrusted or self-signed (common in test suites)."
            )
        else:
            cert_trust = "TRUSTED"
            reason = "C2PA manifest signature, asset hashes, and signing certificate validated cleanly."

        if ai_source_types:
            reason += f" Manifest explicitly asserts AI/algorithmic origin ({', '.join(ai_source_types)})."

        base_details["status"] = "VERIFIED"
        base_details["signature_valid"] = True
        base_details["certificate_trust"] = cert_trust
        base_details["reason"] = reason
        return "VERIFIED", base_details

    except ImportError:
        # Library missing — check raw bytes only to preserve honest marker note
        marker_found = False
        try:
            with path.open("rb") as f:
                head = f.read(2 * 1024 * 1024)
            marker_found = b"c2pa" in head or b"jumb" in head
        except Exception:
            pass
        return "UNAVAILABLE", {
            "status": "UNAVAILABLE",
            "manifest_present": marker_found or None,
            "signature_valid": None,
            "certificate_trust": None,
            "library": "c2pa-python",
            "library_version": None,
            "reason": (
                "Raw C2PA/JUMBF marker detected, but c2pa-python is unavailable for verification."
                if marker_found
                else "c2pa-python verification library is unavailable in this environment."
            ),
            "authenticity_caveat": AUTHENTICITY_CAVEAT,
        }
    except Exception as exc:
        msg = str(exc).strip()
        low = msg.lower()
        if (
            "manifestnotfound" in low
            or "no claim" in low
            or "no jumb" in low
            or ("not found" in low and "manifest" in low)
            or ("no manifest" in low)
        ):
            return "MISSING", {
                "status": "MISSING",
                "manifest_present": False,
                "signature_valid": None,
                "certificate_trust": None,
                "library": "c2pa-python",
                "library_version": lib_ver,
                "sdk_version": sdk_ver,
                "reason": "No C2PA Content Credentials manifest embedded in file.",
                "authenticity_caveat": AUTHENTICITY_CAVEAT,
            }
        if "unsupported" in low or "not supported" in low or "unknown format" in low:
            return "UNAVAILABLE", {
                "status": "UNAVAILABLE",
                "manifest_present": None,
                "signature_valid": None,
                "certificate_trust": None,
                "library": "c2pa-python",
                "library_version": lib_ver,
                "sdk_version": sdk_ver,
                "unsupported_format": ext or "unknown",
                "reason": f"Format '{ext or 'unknown'}' is not supported by c2pa-python ({msg[:180]}).",
                "authenticity_caveat": AUTHENTICITY_CAVEAT,
            }
        if any(k in low for k in ("invalid", "mismatch", "corrupt", "signature", "hash", "malformed")):
            return "INVALID", {
                "status": "INVALID",
                "manifest_present": True,
                "signature_valid": False,
                "certificate_trust": "INVALID",
                "library": "c2pa-python",
                "library_version": lib_ver,
                "sdk_version": sdk_ver,
                "reason": f"C2PA manifest present but verification failed: {msg[:220]}",
                "authenticity_caveat": AUTHENTICITY_CAVEAT,
            }
        return "UNAVAILABLE", {
            "status": "UNAVAILABLE",
            "manifest_present": None,
            "signature_valid": None,
            "certificate_trust": None,
            "library": "c2pa-python",
            "library_version": lib_ver,
            "sdk_version": sdk_ver,
            "reason": f"C2PA verification error: {msg[:220]}",
            "authenticity_caveat": AUTHENTICITY_CAVEAT,
        }
