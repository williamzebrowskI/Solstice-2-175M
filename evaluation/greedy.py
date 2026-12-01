"""Greedy FP32 prompt-lookup decoder used for the recorded public IFEval."""
import mlx.core as mx
import numpy as np
from inference_native.chat_format import serialize

STOP = {0: "unexpected_structure", 1: "document_end", 2: "unexpected_structure", 3: "turn_end"}


def proposal(history, limit):
    # A repeating suffix proposes future tokens. Every proposal is checked by the model.
    for width in (8,4,2):
        suffix=history[-width:]
        for end in range(len(history)-1,width-1,-1):
            if history[end-width:end]==suffix:
                tail=history[end:]
                return (tail*(limit//len(tail)+1))[:limit]
    return []


def generate(model,tokenizer,messages,limit=1024,temperature=0):
    if temperature: raise ValueError('This decoder requires greedy sampling')
    ids,_=serialize(tokenizer,messages,generation=True)
    limit=min(limit,model.cfg.max_seq_len-len(ids))
    if limit<1: raise ValueError('No space to generate')
    history=ids.tolist()
    values,cache=model.logits(mx.array(ids[None]))
    token=mx.argmax(values[0,-1]).item()
    canonical_cache=cache
    canonical_count=0
    out=[]
    reason='token_limit'
    while len(out)<limit:
        if token in STOP:
            reason=STOP[token]
            break
        out.append(token)
        history.append(token)
        if len(out)==limit: break
        guesses=proposal(history,min(48,limit-len(out)-1))
        start=len(history)-1
        logits,next_cache=model.logits(mx.array([[token,*guesses]],dtype=mx.int32),cache)
        scores=logits[0].astype(mx.float32)
        predictions=mx.argmax(scores,axis=-1)
        # Near ties need the original one-token kernels to settle roundoff.
        top=mx.topk(scores,2,axis=-1)
        gaps=mx.abs(top[:,0]-top[:,1])
        preds,gaps=np.asarray(predictions),np.asarray(gaps)
        used=0
        while True:
            token=int(preds[used])
            if gaps[used]<.0005:
                # Rebuild all preceding states exactly as in the release decoder.
                canonical=canonical_cache
                for j in range(canonical_count,len(out)):
                    vals,canonical=model.logits(mx.array([[out[j]]],dtype=mx.int32),canonical)
                    if j%16==15: mx.eval(canonical)
                token=int(mx.argmax(vals[0,-1]).item())
                cache=canonical
                canonical_cache=canonical
                canonical_count=len(out)
                break
            if used>=len(guesses) or guesses[used]!=token or token in STOP:
                length=start+used+1
                cache=[(k[:,:,:length],v[:,:,:length]) for k,v in next_cache] if used<len(guesses) else next_cache
                break
            out.append(token)
            history.append(token)
            used+=1
    return dict(text=tokenizer.decode(out),tokens=len(out),stop_reason=reason)
