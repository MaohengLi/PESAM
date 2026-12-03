"""Optional text-Qwen trajectory consumer. This is not raw audio/video inference."""
import json
import torch
class QwenTrajectoryScorer:
    def __init__(self,model_id='Qwen/Qwen3-0.6B',max_input_tokens=8192):
        from transformers import AutoTokenizer,AutoModelForCausalLM
        self.tokenizer=AutoTokenizer.from_pretrained(model_id,local_files_only=True);self.device='cuda' if torch.cuda.is_available() else 'cpu';self.model=AutoModelForCausalLM.from_pretrained(model_id,local_files_only=True,torch_dtype='auto').to(self.device).eval();self.max_input_tokens=max_input_tokens
    @torch.no_grad()
    def score(self,current,history):
        # Whitelist observable/predicted fields: never serialize dataset labels.
        def public(r):return {k:r[k] for k in ('sample_id','text','start','end','speaker','probabilities','modality_available') if k in r}
        msg=[{'role':'system','content':'Estimate expressed sentiment: 0 strongly negative, 1 negative, 2 neutral, 3 positive, 4 strongly positive. Evidence distributions are predictions, not true emotions. Return one digit.'},{'role':'user','content':json.dumps({'history':[public(r) for r in history],'current':public(current)},ensure_ascii=False)}]
        text=self.tokenizer.apply_chat_template(msg,tokenize=False,add_generation_prompt=True,enable_thinking=False);prompt=self.tokenizer.encode(text,add_special_tokens=False)
        if len(prompt)>self.max_input_tokens:raise ValueError('Prompt budget exceeded; no silent truncation')
        targets=[self.tokenizer.encode(label,add_special_tokens=False) for label in '01234']
        if all(len(t)==1 for t in targets):
            x=torch.tensor([prompt],device=self.device)
            logits=self.model(x).logits[0,-1].float()
            return torch.softmax(logits[[t[0] for t in targets]],0).cpu().numpy()
        scores=[]
        for target in targets:
            x=torch.tensor([prompt+target],device=self.device)
            logits=self.model(x).logits[0,len(prompt)-1:-1].float()
            scores.append(torch.log_softmax(logits,-1).gather(1,torch.tensor(target,device=self.device)[:,None]).sum())
        return torch.softmax(torch.stack(scores),0).cpu().numpy()
