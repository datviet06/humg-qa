"""Đánh giá Word2Vec trên Development_70; tuyệt đối không mở Test_30."""
from __future__ import annotations
import json, time
from pathlib import Path
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
try:
    from .evaluate import find_relevant_chunk_ids, precision_at_k, recall_at_k, reciprocal_rank
    from .w2v_retriever import build_model
except ImportError:
    from evaluate import find_relevant_chunk_ids, precision_at_k, recall_at_k, reciprocal_rank
    from w2v_retriever import build_model
QUESTIONS_FILE = ROOT / 'data/questions/question_bank_NLP_100_cau.xlsx'
CHUNKS_FILE = ROOT / 'data/processed/chunks.csv'
RESULTS_DIR = ROOT / 'results'

def threshold_sweep(details):
    eligible = details[details.is_retrieval_evaluable | (~details.is_in_scope)].copy()
    y = eligible.is_in_scope.astype(bool).to_numpy()
    scores = eligible.top1_score.astype(float).to_numpy()
    rows=[]
    for t in np.unique(np.r_[0., scores, 1.]):
        pred=scores>=t
        tp=int(np.sum(pred & y)); tn=int(np.sum((~pred)&(~y)))
        fp=int(np.sum(pred & (~y))); fn=int(np.sum((~pred)&y))
        p=tp/(tp+fp) if tp+fp else 0.; r=tp/(tp+fn) if tp+fn else 0.
        s=tn/(tn+fp) if tn+fp else 0.
        rows.append({'threshold':float(t),'accuracy':float(np.mean(pred==y)),
          'precision_in_scope':p,'recall_in_scope':r,'specificity_oos':s,
          'balanced_accuracy':(r+s)/2,'TP':tp,'TN':tn,'FP':fp,'FN':fn})
    return pd.DataFrame(rows).sort_values(['balanced_accuracy','accuracy','threshold'],ascending=[False,False,True]).reset_index(drop=True)

def main():
    # Chỉ đọc Development_70; không nạp sheet Test_30.
    qs=pd.read_excel(QUESTIONS_FILE,sheet_name='Development_70')
    chunks=pd.read_csv(CHUNKS_FILE,encoding='utf-8-sig').fillna('')
    retriever=build_model(CHUNKS_FILE,ROOT/'models')
    rows=[]
    for _,q in qs.iterrows():
        start=time.perf_counter(); result=retriever.search(str(q.Question),5); elapsed=time.perf_counter()-start
        ids=result.chunk_id.astype(str).tolist(); scores=result.similarity.astype(float).tolist()
        gold=find_relevant_chunk_ids(q,chunks)
        in_scope=str(q.get('Question_Type','')).strip().lower()!='ngoài phạm vi'
        evaluable=in_scope and bool(gold)
        row={'ID':q.ID,'Question':q.Question,'Question_Type':q.get('Question_Type',''),
          'Document_ID':q.get('Document_ID',''),'Article_Section':q.get('Article_Section',''),
          'source_available_in_chunks':bool(gold),'is_in_scope':in_scope,'is_retrieval_evaluable':evaluable,
          'gold_chunk_count':len(gold),'gold_chunk_ids':json.dumps(gold,ensure_ascii=False),
          'top1_chunk_id':ids[0] if ids else '', 'top1_score':scores[0] if scores else 0.,
          'top1_is_relevant':bool(set(ids[:1])&set(gold)) if evaluable else False,
          'retrieval_time_seconds':elapsed,'ranked_chunk_ids':json.dumps(ids,ensure_ascii=False),
          'ranked_scores':json.dumps(scores)}
        for k in (1,3,5):
            row[f'Precision@{k}']=precision_at_k(set(gold),ids,k) if evaluable else np.nan
            row[f'Recall@{k}']=recall_at_k(set(gold),ids,k) if evaluable else np.nan
        row['Reciprocal_Rank']=reciprocal_rank(set(gold),ids) if evaluable else np.nan
        rows.append(row)
    details=pd.DataFrame(rows); ev=details[details.is_retrieval_evaluable]
    metric_rows=[]
    for k in (1,3,5):
        metric_rows += [{'metric':f'Precision@{k}','value':ev[f'Precision@{k}'].mean(),'n':len(ev)},
                        {'metric':f'Recall@{k}','value':ev[f'Recall@{k}'].mean(),'n':len(ev)}]
    metric_rows += [{'metric':'MRR','value':ev.Reciprocal_Rank.mean(),'n':len(ev)},
      {'metric':'Top1 retrieval accuracy (in-scope only)','value':ev.top1_is_relevant.mean(),'n':len(ev)},
      {'metric':'Mean retrieval time (seconds)','value':details.retrieval_time_seconds.mean(),'n':len(details)}]
    metrics=pd.DataFrame(metric_rows); thresholds=threshold_sweep(details)
    RESULTS_DIR.mkdir(exist_ok=True)
    details.to_csv(RESULTS_DIR/'development_w2v_retrieval_details.csv',index=False,encoding='utf-8-sig')
    metrics.to_csv(RESULTS_DIR/'development_w2v_metrics.csv',index=False,encoding='utf-8-sig')
    thresholds.to_csv(RESULTS_DIR/'development_w2v_threshold_sweep.csv',index=False,encoding='utf-8-sig')
    tf=pd.read_csv(RESULTS_DIR/'development_metrics.csv').rename(columns={'value':'TF-IDF'})
    comparison=tf[['metric','TF-IDF']].merge(metrics[['metric','value']].rename(columns={'value':'Word2Vec'}),on='metric',how='outer')
    comparison.to_csv(RESULTS_DIR/'development_tfidf_vs_w2v.csv',index=False,encoding='utf-8-sig')
    print('\n=== TF-IDF vs WORD2VEC ===\n',comparison.to_string(index=False))
    print('\n=== WORD2VEC METRICS ===\n',metrics.to_string(index=False))
    print('\n=== BEST WORD2VEC THRESHOLD ===\n',thresholds.head(1).to_string(index=False))
    print(f'\nDevelopment={len(qs)}; evaluable={len(ev)}; in-scope missing gold={int((details.is_in_scope & ~details.source_available_in_chunks).sum())}')
if __name__=='__main__': main()
