import os, json, urllib.request, pathlib, re, math, datetime
P=pathlib.Path(__file__).resolve().parent
key=os.environ.get('OPENROUTER_API_KEY')
if not key: raise SystemExit('Set OPENROUTER_API_KEY first.')
model='openai/gpt-4.1-mini'
chunks=[]
for name in ('IBM.txt','Karpathy.txt','Anthropic.md'):
    t=(P/name).read_text(encoding='utf8')
    for section in re.split(r'(?m)(?=^VIDEO \d+|^Kapitel \d+:)',t):
        for i in range(0,len(section),3500):
            if section[i:i+3500].strip(): chunks.append((name,section[i:i+3500]))
def retrieve(q):
    words=set(re.findall(r'[a-z]{4,}',q.lower()))
    return (P/'Anthropic.md').read_text(encoding='utf8')+'\n\n'+'\n\n'.join(n+'\n'+t for n,t in sorted(chunks,key=lambda c:sum(min(3,c[1].lower().count(w)) for w in words)/math.sqrt(max(1,len(c[1]))),reverse=True)[:8])
def call(messages):
    req=urllib.request.Request('https://openrouter.ai/api/v1/chat/completions',data=json.dumps({'model':model,'messages':messages,'temperature':0.3,'max_tokens':900}).encode(),headers={'Authorization':'Bearer '+key,'Content-Type':'application/json'})
    with urllib.request.urlopen(req,timeout=90) as r: return json.load(r)['choices'][0]['message']['content']
base=(P/'AGENTS.md').read_text()+'\n'+(P/'SKILL.md').read_text()
log=[]
def save():
    (P/'interview-transcript.txt').write_text('\n\n'.join(m['role'].upper()+': '+m['content'] for m in log),encoding='utf8')
print('Type start interview to begin.')
if input('You: ').strip().lower()!='start interview': raise SystemExit('Interview not started.')
log.append({'role':'user','content':'Start interview'})
topics=['LLM training tokens prediction AI machine learning','context windows hallucinations retrieval embeddings RAG working memory knowledge','agents tools MCP workflows deterministic business rules accounting','evaluation benchmarks explainability prompt injection business use case steerability next token prediction']
for i,topic in enumerate(topics):
    q=call([{'role':'system','content':base+'\nAsk ONLY question '+str(i+1)+' of 4. Reference excerpts:\n'+retrieve(topic)}]+log)
    print('\nInterviewer:',q); log.append({'role':'assistant','content':q}); save()
    a=input('\nYou: '); log.append({'role':'user','content':a}); save()
feedback=call([{'role':'system','content':base+'\nInterview finished. Give feedback only. Reference excerpts:\n'+'\n'.join(retrieve(t) for t in topics)}]+log)
print('\nFeedback:',feedback); log.append({'role':'assistant','content':feedback}); save()
print('\nSaved interview-transcript.txt')