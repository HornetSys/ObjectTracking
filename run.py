#!/usr/bin/env python3
import argparse, os, sys
sys.path.append(os.path.join(os.path.dirname(__file__), "src"))

def main():
    p = argparse.ArgumentParser(description="Video2LLM launcher")
    p.add_argument("--config", required=True, help="Path to config.yaml")
    p.add_argument("--video", default=None, help="Override video path in config")
    p.add_argument("--video_id", default="clip_001")
    p.add_argument("--out_dir", default="out/clip_001")
    args = p.parse_args()

    try:
        from src.pipeline import run_pipeline
    except Exception as e:
        sys.stderr.write(
            "ERROR: Could not import src.pipeline.run_pipeline.\n"
            "Make sure you've added the pipeline and supporting modules from the implementation plan.\n"
            f"Import error: {e}\n"
        )
        sys.exit(1)

    # Optional override of video path at runtime, if you want to test different files
    if args.video is not None:
        import yaml
        cfg = yaml.safe_load(open(args.config))
        cfg['video'] = args.video
        tmp_cfg = args.config + ".tmp_override.yaml"
        with open(tmp_cfg, "w") as f:
            yaml.safe_dump(cfg, f)
        cfg_path = tmp_cfg
    else:
        cfg_path = args.config

    os.makedirs(args.out_dir, exist_ok=True)
    run_pipeline(cfg_path, video_id=args.video_id, out_dir=args.out_dir)

if __name__ == "__main__":
    main()

