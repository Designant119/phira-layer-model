import json,time,os
p='/home/user/.zcode/cli/rollout/model-io-sess_1afd405d-ca9c-44eb-bb98-d08fcc810f90.jsonl'
n=0; out=[]
with open(p) as f:
    for line in f:
        try: d=json.loads(line)
        except: continue
        n+=1
        r=d.get('response') or {}
        t=(r.get('text') or '').strip()
        if t: out.append('[turn '+str(n)+'] '+t)
        for c in (r.get('toolCalls') or []): out.append('   -> '+str(c.get('name'))+' '+str(c.get('input'))[:110].replace('\n',' '))
print('\n'.join(out[-8:]))
print('=== turns '+str(n)+' | '+str(round(os.path.getsize(p)/1024))+'KB | mtime '+time.strftime('%H:%M:%S',time.localtime(os.path.getmtime(p))))
