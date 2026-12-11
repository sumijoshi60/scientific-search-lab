"""Experimental input staging only; production weights and FP32 batches retained."""
from time import perf_counter
import numpy as np
from quality_cross_encoder import MiniLM
from tinybert_reranker import rank_from_scores


class PackedInputMiniLM(MiniLM):
    def rerank(self,query,documents):
        if not query.strip():raise ValueError('A query is required')
        started=perf_counter()
        texts=[d['title']+'\n'+d['text'] for d in documents]
        unique=list(dict.fromkeys(texts))
        if not unique:return [],dict(seconds=0.,candidates=0,unique_texts=0,device=self.device,batch_size=self.batch_size,model_passes=0,score_readbacks=0,input_tensor_transfers=0)
        tokens=self.tokenizer([query]*len(unique),unique,max_length=512,truncation='only_second',padding=False)
        order=sorted(range(len(unique)),key=lambda i:(-len(tokens['input_ids'][i]),i))
        cpu_batches=[];flat_parts=[];layouts=[];offset=0
        #Pad every batch to exactly its original length, not to a global length.
        for start in range(0,len(order),self.batch_size):
            indices=order[start:start+self.batch_size]
            batch=[{key:values[i] for key,values in tokens.items()} for i in indices]
            encoded=self.tokenizer.pad(batch,padding=True,return_tensors='pt')
            cpu_batches.append(encoded)
            for key,tensor in encoded.items():
                if tensor.dtype!=self.torch.int64 or tensor.device.type!='cpu':raise ValueError('Expected CPU int64 token inputs')
                count=tensor.numel();flat_parts.append(tensor.reshape(-1))
                layouts.append((len(cpu_batches)-1,key,offset,count,tuple(tensor.shape)));offset+=count
        packed_cpu=self.torch.cat(flat_parts)
        #Validate exact integer content and every original per-batch shape on CPU.
        #This check is included in timings and requires no device readbacks.
        for batch,key,start,count,shape in layouts:
            if not self.torch.equal(packed_cpu.narrow(0,start,count).view(shape),cpu_batches[batch][key]):
                raise ValueError('Packing altered token inputs')
        preparation_seconds=perf_counter()-started
        tick=perf_counter()
        #Blocking transfer; no unsafe non_blocking change or omitted readiness check.
        packed_gpu=packed_cpu.to(self.device)
        input_transfer_seconds=perf_counter()-tick
        tick=perf_counter();gpu_batches=[{} for _ in cpu_batches]
        for batch,key,start,count,shape in layouts:
            view=packed_gpu.narrow(0,start,count).view(shape)
            if not view.is_contiguous() or view.dtype!=cpu_batches[batch][key].dtype:
                raise ValueError('Packed GPU view changed layout or dtype')
            gpu_batches[batch][key]=view
        view_setup_seconds=perf_counter()-tick
        tick=perf_counter();parts=[]
        for encoded in gpu_batches:
            with self.torch.inference_mode():scores=self.model(**encoded).logits.detach().reshape(-1)
            if scores.numel()!=encoded['input_ids'].shape[0]:raise ValueError('Invalid score count')
            parts.append(scores)
        forward_submission_seconds=perf_counter()-tick
        tick=perf_counter()
        with self.torch.inference_mode():values=self.torch.cat(parts).cpu().numpy().reshape(-1)
        score_collection_seconds=perf_counter()-tick
        if len(values)!=len(unique) or not np.all(np.isfinite(values)):raise ValueError('Invalid reranker scores')
        unique_scores=np.zeros(len(unique),dtype=np.float64);unique_scores[order]=values
        lookup=dict(zip(unique,unique_scores));scores=[lookup[text] for text in texts]
        ranked=rank_from_scores(documents,scores)
        return ranked,dict(seconds=perf_counter()-started,candidates=len(documents),unique_texts=len(unique),
            device=self.device,batch_size=self.batch_size,model_passes=len(parts),score_readbacks=1,
            input_tensor_transfers=1,packed_input_bytes=packed_cpu.numel()*packed_cpu.element_size(),
            original_input_tensors=len(layouts),original_shapes=[list(t.shape) for b in cpu_batches for t in b.values()],
            packed_inputs_exact=True,stages=dict(preparation_seconds=preparation_seconds,input_transfer_seconds=input_transfer_seconds,
                view_setup_seconds=view_setup_seconds,forward_submission_seconds=forward_submission_seconds,
                score_collection_seconds=score_collection_seconds))
