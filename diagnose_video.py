"""Diagnostic script to pinpoint why the pipeline isn't producing video.

Run from the project root:
    python diagnose_video.py
"""

import os
import subprocess
import shutil
import sys
from pathlib import Path


def check(label: str, passed: bool, detail: str = ""):
    status = "PASS" if passed else "FAIL"
    icon = "+" if passed else "!"
    print(f"  [{icon}] {label}: {status}")
    if detail:
        print(f"      {detail}")
    return passed


def main():
    print("=" * 60)
    print("  Video Pipeline Diagnostic")
    print("=" * 60)

    all_ok = True

    # ── 1. Check Manim is available ────────────────────────────
    print("\n1. Manim CLI availability")
    try:
        r = subprocess.run(["manim", "--version"], capture_output=True, text=True, timeout=15)
        version = r.stdout.strip() or r.stderr.strip()
        all_ok &= check("manim --version", r.returncode == 0, version)
    except FileNotFoundError:
        all_ok &= check("manim in PATH", False, "manim command not found")
    except Exception as e:
        all_ok &= check("manim in PATH", False, str(e))

    # ── 2. Check FFmpeg is available ───────────────────────────
    print("\n2. FFmpeg availability (needed for audio-video merge)")
    for cmd in ["ffmpeg", "ffprobe"]:
        try:
            r = subprocess.run([cmd, "-version"], capture_output=True, text=True, timeout=10)
            first_line = (r.stdout or "").split("\n")[0]
            all_ok &= check(f"{cmd} in PATH", r.returncode == 0, first_line)
        except FileNotFoundError:
            all_ok &= check(f"{cmd} in PATH", False,
                            "Not found. Install from https://ffmpeg.org/download.html")
        except Exception as e:
            all_ok &= check(f"{cmd} in PATH", False, str(e))

    # ── 3. Find existing scene files ───────────────────────────
    print("\n3. Scene files in output/")
    output_dir = Path("output")
    scene_files = sorted(output_dir.rglob("scene_*.py")) if output_dir.exists() else []
    check("Scene .py files found", len(scene_files) > 0,
          f"Found {len(scene_files)} files")
    for sf in scene_files[:5]:
        print(f"      - {sf}  ({sf.stat().st_size:,} bytes)")

    # ── 4. Try rendering the first scene file ──────────────────
    if scene_files:
        scene_file = scene_files[-1]  # Most recent
        print(f"\n4. Test render: {scene_file.name}")

        # Detect class name
        class_name = None
        try:
            import ast
            source = scene_file.read_text(encoding="utf-8")
            tree = ast.parse(source)
            for node in ast.walk(tree):
                if isinstance(node, ast.ClassDef):
                    for base in node.bases:
                        if isinstance(base, ast.Name) and base.id in (
                            "Scene", "ThreeDScene", "MovingCameraScene"
                        ):
                            class_name = node.name
                            break
                    if class_name:
                        break
        except Exception as e:
            check("Parse scene file", False, str(e))

        if class_name:
            check("Scene class detected", True, class_name)

            # Render with --media_dir pointing to a test location
            test_media = str(scene_file.parent / "media")
            cmd = [
                "manim", "-qm",
                "--media_dir", test_media,
                str(scene_file), class_name
            ]
            print(f"      Command: {' '.join(cmd)}")
            print(f"      Rendering... (this may take 30-120 seconds)")

            try:
                r = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
                all_ok &= check("manim render", r.returncode == 0,
                                f"exit code {r.returncode}")
                if r.returncode != 0:
                    # Show error output
                    stderr = r.stderr[:1000] if r.stderr else "No stderr"
                    print(f"      STDERR:\n{stderr}")
                    stdout = r.stdout[:500] if r.stdout else ""
                    if stdout:
                        print(f"      STDOUT:\n{stdout}")
                else:
                    # Search for the rendered video
                    media_path = Path(test_media)
                    mp4s = sorted(media_path.rglob("*.mp4"))
                    if mp4s:
                        for mp4 in mp4s:
                            size_mb = mp4.stat().st_size / (1024 * 1024)
                            print(f"      VIDEO: {mp4}  ({size_mb:.1f} MB)")
                        check("Video file produced", True, str(mp4s[0]))
                    else:
                        check("Video file produced", False,
                              f"No .mp4 found in {test_media}")
                        # Search broader
                        all_mp4s = sorted(Path(".").rglob(f"{class_name}.mp4"))
                        if all_mp4s:
                            print(f"      Found elsewhere: {all_mp4s[0]}")

            except FileNotFoundError:
                all_ok &= check("manim render", False, "manim not in PATH")
            except subprocess.TimeoutExpired:
                all_ok &= check("manim render", False, "Timed out after 300s")
            except Exception as e:
                all_ok &= check("manim render", False, str(e))
        else:
            check("Scene class detected", False, "No Scene subclass found in file")

    # ── 5. FFmpeg via Manim fallback ─────────────────────────────
    print("\n5. FFmpeg discovery (Manim fallback)")
    try:
        from src.utils.ffmpeg_finder import get_ffmpeg, get_ffprobe, ffmpeg_available
        ffmpeg_path = get_ffmpeg()
        ffprobe_path = get_ffprobe()
        check("get_ffmpeg()", ffmpeg_path != "ffmpeg", ffmpeg_path)
        check("get_ffprobe()", ffprobe_path != "ffprobe", ffprobe_path)
        avail = ffmpeg_available()
        all_ok &= check("ffmpeg_available()", avail,
                         "Can invoke ffmpeg" if avail else "Cannot invoke ffmpeg")
    except Exception as e:
        check("FFmpeg finder import", False, str(e))

    # ── 6. Check pipeline video renderer code path ─────────────
    print("\n6. Pipeline code path check")
    try:
        from src.agents.video_renderer import VideoRendererAgent, VideoRendererInput
        agent = VideoRendererAgent()
        check("VideoRendererAgent import", True)
    except Exception as e:
        check("VideoRendererAgent import", False, str(e))

    try:
        from src.schemas.output_manifest import OutputFile
        f = OutputFile(path="scene_scene_001.py", size_bytes=100, type="animation_code")
        has_path = hasattr(f, 'path')
        has_file_path = hasattr(f, 'file_path')
        check("OutputFile.path attribute", has_path, f"path={has_path}, file_path={has_file_path}")
        if has_file_path:
            print("      WARNING: Pipeline was using 'file_path' but OutputFile has 'path'!")
    except Exception as e:
        check("OutputFile schema", False, str(e))

    # ── Summary ────────────────────────────────────────────────
    print("\n" + "=" * 60)
    if all_ok:
        print("  All checks passed! Re-run the pipeline to generate video.")
    else:
        print("  Some checks failed. Fix the issues above and re-run.")
    print("=" * 60)


if __name__ == "__main__":
    main()
