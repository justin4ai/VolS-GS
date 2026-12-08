import json
import math
import os
from argparse import ArgumentParser
from collections import Counter

NUM_FRAMES = {"train": 2000, "test": 400}


def load_exclude_list(scene):
    path = os.path.join(scene, "exclude_list.txt")
    if not os.path.exists(path):
        return set()
    with open(path) as f:
        return {line.strip().replace(".png", "") for line in f if line.strip()}


def remove_duplicates(frames, split):
    count = Counter(frame["file_path"] for frame in frames)
    if split == "test":
        return [frame for frame in frames if count[frame["file_path"]] == 1]
    last = {frame["file_path"]: i for i, frame in enumerate(frames)}
    return [frame for i, frame in enumerate(frames) if last[frame["file_path"]] == i]


def flatten_light_stage(contents, exclude, split):
    frames = []
    for view in contents["frames"]:
        focal = 0.5 * view["width"] / math.tan(0.5 * contents["camera_angle_x"])
        for file_path, pl_pos in zip(view["file_paths"], view["light_positions"]):
            if os.path.basename(file_path) not in exclude:
                frames.append({"file_path": file_path,
                               "pl_pos": pl_pos,
                               "transform_matrix": view["transform_matrix"],
                               "camera_intrinsics": [view["cx"], view["cy"], focal, focal]})
    num = NUM_FRAMES[split]
    if len(frames) > num:
        step = len(frames) / float(num)
        frames = [frames[int(i * step)] for i in range(num)]
    return frames


def backup(scene, name):
    root, ext = os.path.splitext(name)
    src, dst = os.path.join(scene, name), os.path.join(scene, root + "_original" + ext)
    if os.path.exists(src) and not os.path.exists(dst):
        os.rename(src, dst)
    return dst


def prepare(scene):
    exclude = load_exclude_list(scene)
    for split in ["train", "test"]:
        name = "transforms_{}.json".format(split)
        with open(backup(scene, name)) as f:
            contents = json.load(f)
        light_stage = "file_path" not in contents["frames"][0]
        total = sum(len(frame["file_paths"]) if light_stage else 1 for frame in contents["frames"])
        if light_stage:
            contents["frames"] = flatten_light_stage(contents, exclude, split)
        else:
            contents["frames"] = remove_duplicates(contents["frames"], split)
        with open(os.path.join(scene, name), "w") as f:
            json.dump(contents, f)
        print("{} {}: {} -> {} images".format(scene, split, total, len(contents["frames"])))
    backup(scene, "points3d.ply")


if __name__ == "__main__":
    parser = ArgumentParser(description="Dataset preparation script")
    parser.add_argument("scenes", nargs="+")
    for scene in parser.parse_args().scenes:
        prepare(scene)
