import subprocess, json
prompt = open("REPLY.md").read()
full = ("这是我按你上一轮三条建议做完的实测回执。请逐条核对，特别是第 1 问：结论成不成立、有没有虚高。"
        "判断要硬，不要客套。\n\n" + prompt)
p = subprocess.run(["zcode","--prompt",full,"--reasoning","max","--model","glm-5.4",
                    "--cwd","/home/user/Doubao/chats/38453392661469954/robot_chartimg_work","--json"],
                   capture_output=True, text=True, timeout=2400)
raw=p.stdout; dec=json.JSONDecoder()
for i,ch in enumerate(raw):
    if ch=='{':
        try:
            o,_=dec.raw_decode(raw[i:]); print((o.get("response") or "").strip()); break
        except Exception: continue
else: print("[NO JSON]", raw[-500:])
