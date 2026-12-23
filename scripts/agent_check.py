"""Drive the running Streamlit app through its agent API and summarize the tree.

Usage: python scripts/agent_check.py [json-payload-file]
Prints status, element types with key props, and any exceptions.
"""
import json
import sys
import urllib.request

URL = "http://127.0.0.1:8765/_stcore/agent/interact"


def summarize(node, depth=0):
    out = []
    t = node.get("type")
    props = node.get("props", {}) or {}
    line = "  " * depth + t
    if "key" in node:
        line += f"  key={node['key']}"
    if node.get("value") is not None and not isinstance(node.get("value"), dict):
        v = str(node["value"])
        line += f"  value={v[:40]}"
    elif "value" in node and isinstance(node.get("value"), dict):
        line += f"  value={json.dumps(node['value'])[:40]}"
    for p in ("label", "title"):
        if props.get(p):
            line += f"  {p}={str(props[p])[:40]}"
    if t == "exception":
        line += f"  !! {props.get('type')}: {props.get('message')}"
    if t in ("dataframe", "echarts_chart", "metric", "text", "markdown",
             "multiselect", "segmented_control", "slider", "number_input",
             "date_input", "button", "toggle", "tabs", "tab", "info", "warning",
             "error", "caption", "subheader", "title", "download_button", "pills",
             "expander", "card", "container", "metric"):
        out.append(line)
    else:
        out.append(line)
    for child in node.get("children", []) or []:
        out.extend(summarize(child, depth + 1))
    return out


def main():
    payload = {}
    if len(sys.argv) > 1:
        payload = json.loads(open(sys.argv[1], encoding="utf-8").read())
    req = urllib.request.Request(
        URL, data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as resp:
        body = json.loads(resp.read())
    open("agent_last.json", "w", encoding="utf-8").write(json.dumps(body, indent=1))
    print("status:", body.get("status"), "| session:", body.get("session_id"))
    if body.get("error"):
        print("ERROR:", body["error"])
        return
    for line in summarize(body.get("tree", {})):
        print(line)
    acts = [a.get("key") for a in body.get("actions", [])]
    print("actions:", acts[:40])


if __name__ == "__main__":
    main()
