import json
import urllib.request
from pathlib import Path

URL = "http://127.0.0.1:8000"   # Desktop app; manual installs usually use 8188
WORKFLOW = Path(__file__).resolve().parents[1] / "workflow_api.json"

MOODS = {
    "calm": "slowly and calmly, soft light",
    "energetic": "moving steadily, bright light",
    "intense": "fast, powerful movements, dramatic light",
}


def send(subject, mood, image_name):
    flow = json.loads(WORKFLOW.read_text(encoding="utf-8"))
    for node in flow.values():
        title = node.get("_meta", {}).get("title", "")
        if node["class_type"] == "CLIPTextEncode" and "Positive" in title:
            node["inputs"]["text"] = f"{subject}, {MOODS[mood]}"
        if node["class_type"] == "LoadImage":
            node["inputs"]["image"] = image_name

    req = urllib.request.Request(
        f"{URL}/prompt",
        data=json.dumps({"prompt": flow}).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req) as res:
        return json.load(res)["prompt_id"]


if __name__ == "__main__":
    print(send("a shark swimming in blue water", "calm", "shark.png"))