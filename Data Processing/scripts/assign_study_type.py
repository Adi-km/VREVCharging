import json
import csv
from pathlib import Path


def str_is_truthy(s):
    if s is None:
        return False
    if isinstance(s, bool):
        return s
    s = str(s).strip()
    return s.lower() in ("true", "1", "yes", "y")


def detect_ai_in_interactions(csv_path: Path) -> bool:
    if not csv_path.exists():
        return False
    try:
        with csv_path.open("r", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            # decide which columns may indicate AI
            fieldnames = [fn.lower() for fn in (reader.fieldnames or [])]
            ai_fields = [fn for fn in fieldnames if "ai" in fn or "assistant" in fn]
            # always consider 'page' and 'page_parsed_json' too
            for row in reader:
                # check ai-like columns
                for af in ai_fields:
                    val = row.get(af) if af in row else row.get(next((f for f in row if f.lower()==af), af))
                    if str_is_truthy(val):
                        return True
                # check 'page' for assistant pages
                page = row.get("page", "") or ""
                if "assistant" in page.lower():
                    return True
                # parse page_parsed_json if present for rag_enabled/assistant markers
                pp = row.get("page_parsed_json") or row.get("page_parsed_json")
                if pp:
                    try:
                        pj = json.loads(pp)
                        if pj.get("page") == "assistant_chat":
                            return True
                        if str_is_truthy(pj.get("rag_enabled")):  # rag_enabled signals retrieval-augmented generation usage
                            return True
                    except Exception:
                        # ignore JSON parse issues
                        pass
    except Exception:
        return False
    return False


def main():
    repo_root = Path(__file__).resolve().parent.parent
    preproc = repo_root / "pre_processed_data"
    out = {}
    if not preproc.exists():
        print(f"pre_processed_data directory not found at {preproc}")
        return

    for session in sorted(preproc.iterdir()):
        if not session.is_dir():
            continue
        # only process session folders
        if not session.name.startswith("session_"):
            continue
        incident_mode = None
        syscfg = session / "system_config.json"
        if syscfg.exists():
            try:
                cfg = json.loads(syscfg.read_text(encoding="utf-8"))
                incident_mode = cfg.get("game_config", {}).get("incident_mode")
            except Exception:
                incident_mode = None

        interactions = session / "interactions_preprocessed.csv"
        ai_used = detect_ai_in_interactions(interactions)

        out[session.name] = {"incident_mode": incident_mode, "AI": bool(ai_used)}

    target = preproc / "study_types.json"
    target.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Wrote study types for {len(out)} sessions to {target}")


if __name__ == "__main__":
    main()
