import subprocess, json, sys
prompt = open("PROBLEM.md").read()
full = ("请阅读下面这份现状说明，回答末尾的 3 个问题。要求：判断要硬，不要客套；行不通的方向直接说；"
        "不要重复文中已列出的负结果。\n\n" + prompt)
p = subprocess.run(["zcode","--prompt",full,"--reasoning","max","--model","glm-5.4",
                    "--cwd","/home/user/Doubao/chats/38453392661469954/robot_chartimg_work","--json"],
                   capture_output=True, text=True, timeout=1500)
raw = p.stdout
dec = json.JSONDecoder()
for i,ch in enumerate(raw):
    if ch=='{':
        try:
            o,_ = dec.raw_decode(raw[i:])
            print((o.get("response") or "").strip())
            print("\n[session]", o.get("sessionId"), "[usage]", json.dumps(o.get("usage"),ensure_ascii=False))
            break
        except Exception: continue
else:
    print("[NO JSON]", raw[-800:])
