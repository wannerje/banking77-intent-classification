"""Run from the Banking77 repo with uv run scripts/benchmark_latency.py.
--history plots existing run logs separately by device. Default: fresh CUDA
profiling using random weights and real tokenizers, no trained checkpoints.
--adapters instead times the same model with and without LoRA adapters, in the
dtype it was trained in (mean pooling + MLP): what the adapters cost at inference,
and so what merging them into the weights would save (a merged model is the plain one).
"""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean
from html import escape
from datetime import datetime

BERT = 'google-bert/bert-large-cased'
DEB = 'microsoft/deberta-v3-large'
QWEN = [f'Qwen/Qwen3-{size}B-Base' for size in ('0.6','1.7','4','8')]
PATHS = [(BERT,'logreg'), (BERT,'mean'), (BERT,'vector'), (DEB,'mean'),
         *((q,'mean') for q in QWEN), (QWEN[2],'last'), (QWEN[2],'vector')]
TARGETS = ('q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj')
# LoRA layers per architecture, as in finetune.py: (submodule, layer names)
LORA_TARGETS = {'qwen3': ('layers', TARGETS), 'bert': ('encoder', ('query','key','value','dense')),
                'deberta-v2': ('encoder', ('query_proj','key_proj','value_proj','dense'))}
# --adapters: (checkpoint, dtype, LoRA adapters or not)
ADAPTER_PATHS = [(BERT,'float32',False), (BERT,'float32',True), (DEB,'float32',False), (DEB,'float32',True),
                 *((q,'bfloat16',lora) for q in QWEN for lora in (False, True)), (QWEN[0],'float32',False)]


def label(checkpoint, mode):
    name = {BERT:'BERT-large', DEB:'DeBERTa-v3-large'}.get(checkpoint,
            checkpoint.split('/')[-1].removesuffix('-Base') + ' LoRA')
    return name + ' · ' + {'logreg':'mean + LogReg', 'mean':'mean + MLP',
                            'vector':'vector + MLP', 'last':'last + MLP'}[mode]


def history():
    groups = {}
    for path in sorted(Path('runs').glob('*.json')):
        d = json.loads(path.read_text())
        e = d.get('efficiency') or {}
        inf = e.get('inference')
        if not inf or not d.get('metrics',{}).get('test_acc'):
            continue
        c, env = d['config'], e['environment']
        mode = 'logreg' if c['approach']=='logreg' else c['pooling']
        gpu = env.get('gpu') or c['device'].upper()
        title = label(c['checkpoint'], mode)
        if c['checkpoint']==BERT:
            title += ' · ' + ('full' if c['approach']=='finetune' else 'frozen')
        key = (gpu, title, inf['latency_batch_1']['n'])
        groups.setdefault(key,[]).append((path.name,inf))
    return groups


def export(out, groups, historic):
    rows = []
    for (gpu, title, n), runs in groups.items():
        vals = [inf['latency_batch_1'] for _,inf in runs]
        rows.append(dict(device=gpu,configuration=title,messages=n,runs=len(vals),
            p50_ms=round(mean(v['p50_ms'] for v in vals),2),
            p95_ms=round(mean(v['p95_ms'] for v in vals),2),
            mean_ms=round(mean(v['mean_ms'] for v in vals),2),
            source=' | '.join(name for name,_ in runs)))
    if not rows:
        raise ValueError('No timed runs found in runs/')
    with (out/'latency.csv').open('w',newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    parts = []
    def text(x,y,s,size=15,weight=400,color='#16334a',anchor='start'):
        parts.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{color}" text-anchor="{anchor}">{escape(s)}</text>')
    text(24,36,'Banking77   /   Single-message inference latency',24,700)
    text(24,63,'Saved trained runs · compare within each device only' if historic else
         'Architecture timing · random weights · real Banking77 messages',16)
    text(24,88,'Raw text to class prediction  ·  Batch 1  ·  P50 in teal, P95 in gray  ·  Values averaged across runs',14)
    y=104
    for gpu in dict.fromkeys(row['device'] for row in rows):
        data=sorted([r for r in rows if r['device']==gpu],key=lambda r:r['p50_ms'])
        y+=32
        text(24,y,gpu,17,700)
        for x,t in [(754,'P50 ms'),(845,'P95 ms'),(952,'Texts × runs')]:
            text(x,y,t,13,600,anchor='end')
        scale=305/max(0.01,max(r['p95_ms'] for r in data))
        for r in data:
            y+=32
            text(24,y,r['configuration'],14)
            for k,col in [('p95_ms','#ccd9e4'),('p50_ms','#08796e')]:
                parts.append(f'<rect x="360" y="{y-11}" width="{scale*r[k]:.2f}" height="11" rx="3" fill="{col}"/>')
            for x,k in [(754,'p50_ms'),(845,'p95_ms')]:
                text(x,y,f'{r[k]:.2f}',15,600,anchor='end')
            text(952,y,f"{r['messages']} × {r['runs']}",14,anchor='end')
        y+=14
    text(24,y+20,'Bar lengths use a separate scale for each device.' if historic else
         'BERT mean and vector MLP paths each cover both frozen and fully fine-tuned BERT.',14)
    (out/'latency.svg').write_text(f'<svg xmlns="http://www.w3.org/2000/svg" width="980" height="{y+44}" font-family="Arial,sans-serif"><rect width="100%" height="100%" fill="#f7fafc"/>'+''.join(parts)+'</svg>')


def profile(checkpoint,mode,device,texts,args,lora=None,dtype=None):
    """lora / dtype: None = as in the original runs (LoRA and bfloat16 for Qwen3 only)."""
    import torch
    import numpy as np
    from transformers import AutoConfig, AutoModel, AutoTokenizer
    from banking77.benchmark import benchmark_inference
    from banking77.classifier import build_classifier, make_logreg
    from banking77.finetune import EncoderClassifier
    from banking77.pooling import AttentionPooling, mean_pool
    from banking77.lora import add_lora
    torch.manual_seed(1234)
    cfg=AutoConfig.from_pretrained(checkpoint)
    tok=AutoTokenizer.from_pretrained(checkpoint)
    if hasattr(cfg,'use_cache'):
        cfg.use_cache=False
    if dtype is None:
        dtype='bfloat16' if checkpoint in QWEN else 'float32'
    if lora is None:
        lora=checkpoint in QWEN
    with torch.device(device):
        encoder=AutoModel.from_config(cfg,dtype=getattr(torch,dtype)).eval()
    h=cfg.hidden_size
    if lora:
        scope,targets=LORA_TARGETS[cfg.model_type]
        add_lora(encoder,targets,16,32,0.05,scope=scope)
    if mode=='logreg':
        # Initialize sklearn's scaler and classifier on synthetic embeddings.
        reg=make_logreg(0.0316).fit(np.random.default_rng(1234).normal(size=(77,h)),np.arange(77))
        def forward(inputs):
            vectors=mean_pool(encoder(**inputs).last_hidden_state,inputs['attention_mask'])
            return reg.predict_proba(vectors.cpu().numpy())
    else:
        vector=mode=='vector'
        head=build_classifier(h,77,512 if vector else 1024,0.57 if vector else 0.58)
        pool=AttentionPooling(h,512) if vector else mode
        forward=EncoderClassifier(encoder,head,pool).to(device).eval()
    def preprocess(batch):
        return tok(batch,padding=True,truncation=True,return_tensors='pt').to(device)
    return [benchmark_inference(preprocess,forward,texts,device,latency_n=len(texts),
            warmup=50,batch_size=32) for _ in range(args.repeats)]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--history',action='store_true')
    p.add_argument('--out',type=Path)
    p.add_argument('--repeats',type=int,default=3)
    p.add_argument('--limit',type=int,default=3080)
    p.add_argument('--device',choices=['cuda','cpu','mps'],default='cuda')
    p.add_argument('--only',type=int,help='Path index, for quick checks')
    p.add_argument('--adapters',action='store_true',help='time each model with and without LoRA adapters (ADAPTER_PATHS)')
    args=p.parse_args()
    if not 0<args.limit<=3080 or args.repeats<1:
        p.error('Use 1–3080 messages and at least one repeat')
    out=args.out or Path('latency')/datetime.now().strftime('%Y%m%d-%H%M%S')
    out.mkdir(parents=True,exist_ok=False)
    if args.history:
        return export(out,history(),True)
    import gc
    import torch
    from datasets import load_dataset
    from banking77.benchmark import environment_info, free_memory
    device=torch.device(args.device)
    if device.type=='cuda' and not torch.cuda.is_available():
        p.error('Run on a CUDA machine or select --device cpu or mps for a local check')
    if device.type=='cuda' and args.only in (None,4,5,6,7,8,9) and not torch.cuda.is_bf16_supported():
        p.error('Qwen3 requires bfloat16 support')
    ds=load_dataset('PolyAI/banking77',split='test')
    assert len(ds)==3080
    texts=list(ds['text'])[:args.limit]
    env=environment_info(device)
    meta=dict(environment=env,weights='random',seed=1234,repeats=args.repeats,
              n=len(texts),dataset='PolyAI/banking77 test',warmup=50,batch_size=1,adapters=args.adapters)
    (out/'environment.json').write_text(json.dumps(meta,indent=2))
    groups={}
    if args.adapters:
        for i,(name,dtype,lora) in enumerate(ADAPTER_PATHS):
            if args.only is not None and i!=args.only:
                continue
            title=label(name,'mean').split(' · ')[0].removesuffix(' LoRA')+f' · {dtype} · '+('LoRA adapters' if lora else 'no adapters')
            print(i,title,flush=True)
            data=profile(name,'mean',device,texts,args,lora=lora,dtype=dtype)
            file=out/f'adapters-{i}.json'
            file.write_text(json.dumps(dict(checkpoint=name,dtype=dtype,lora=lora,measurements=data),indent=2))
            groups[env.get('gpu') or device.type,title,len(texts)]=[(file.name,d) for d in data]
            export(out,groups,False)
            gc.collect()
            free_memory(device)
        print(out)
        return
    for i,(name,mode) in enumerate(PATHS):
        if args.only is not None and i!=args.only:
            continue
        title=label(name,mode)
        print(i,title,flush=True)
        data=profile(name,mode,device,texts,args)
        file=out/f'path-{i}.json'
        file.write_text(json.dumps(dict(checkpoint=name,mode=mode,measurements=data),indent=2))
        groups[env.get('gpu') or device.type,title,len(texts)]=[(file.name,d) for d in data]
        export(out,groups,False)
        gc.collect()
        free_memory(device)
    print(out)

if __name__=='__main__':
    main()
