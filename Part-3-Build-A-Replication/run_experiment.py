import os, json, csv, urllib.request, random, time, re
from pathlib import Path
ROOT=Path(__file__).resolve().parent
key=os.environ.get("OPENROUTER_API_KEY")
if not key: raise SystemExit("Set OPENROUTER_API_KEY first.")
questions=json.loads((ROOT/"questions.json").read_text())
jobs=[(q,f) for q in questions for f in ("mcq","open")]
random.Random(42).shuffle(jobs)
out=ROOT/"results"/"raw_responses.csv"
out.parent.mkdir(exist_ok=True)
fields=["id","discipline","format","prompt","response","correct","status","model"]
done=set()
if out.exists():
    with out.open(encoding="utf-8",newline="") as f:
        done={(r["id"],r["format"]) for r in csv.DictReader(f) if r["status"]=="ok"}
with out.open("a",encoding="utf-8",newline="") as f:
    w=csv.DictWriter(f,fieldnames=fields)
    if f.tell()==0: w.writeheader()
    for q,fmt in jobs:
        if (q["id"],fmt) in done: continue
        prompt=q["question"]+" All monetary amounts are in the same currency."
        if fmt=="mcq":
            prompt+="\n"+"\n".join(f"{chr(65+i)}. {v:.2f}" for i,v in enumerate(q["options"]))+"\nReturn only the letter of the correct option."
        else: prompt+="\nReturn only the numeric answer, rounded to two decimal places if necessary."
        model="openai/gpt-4.1-mini"
        body={"model":model,"temperature":0,"max_tokens":100,"messages":[{"role":"user","content":prompt}]}
        row=dict(id=q["id"],discipline=q["discipline"],format=fmt,prompt=prompt,response="",correct="",status="error",model=model)
        try:
            req=urllib.request.Request("https://openrouter.ai/api/v1/chat/completions",data=json.dumps(body).encode(),headers={"Authorization":"Bearer "+key,"Content-Type":"application/json"})
            with urllib.request.urlopen(req,timeout=60) as res: data=json.load(res)
            ans=data["choices"][0]["message"]["content"].strip()
            row["response"]=ans
            if fmt=="mcq":
                m=re.fullmatch(r"([A-D])[.)]?",ans.upper())
                correct=bool(m and abs(q["options"][ord(m[1])-65]-q["answer"])<0.005)
            else:
                try: correct=abs(float(ans.replace(",",""))-q["answer"])<0.005
                except ValueError: correct=False
            row.update(correct=int(correct),status="ok")
        except Exception as e:
            row["response"]=type(e).__name__+": "+str(e)
        w.writerow(row);f.flush()
        print(q["id"],fmt,row["status"],row["correct"],flush=True)
        time.sleep(0.3)
