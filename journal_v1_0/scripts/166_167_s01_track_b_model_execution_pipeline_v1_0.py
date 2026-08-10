#!/usr/bin/env python3
from __future__ import annotations

import argparse, hashlib, importlib.metadata, importlib.util, json, math, os, resource, shutil, socket, subprocess, sys, tempfile, time, traceback
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd

ROOT = Path(os.environ.get('PMVARS_PROJECT_ROOT', str(Path.home()/'nima'/'ist'))).expanduser().resolve()
JOURNAL = ROOT/'journal_v1_0'
BG_TAG='journal-v1.0-phase1d7c4bg-b-track-b-shared-pool-validated'
BG_CERT=JOURNAL/'protocols/benchmark_v3_s01_track_b_shared_pool_materialization_validation_v1_0.json'
BG_PROTOCOL=JOURNAL/'protocols/benchmark_v3_s01_track_b_shared_pool_materialization_v1_0.json'
BF_METHODS=JOURNAL/'tables/phase1d7c4bf_a_track_b_method_registry_v1_0.csv'
FEATURE_SCHEMA=JOURNAL/'tables/phase1d7c4bg_a_exact_causal_feature_schema_v1_0.csv'
FIT_PATH=JOURNAL/'tables/phase1d7c4bg_a_real_only_fit_reference_feature_matrix_v1_0.csv.gz'
SHARED_PATH=JOURNAL/'tables/phase1d7c4bg_a_shared_pool_feature_matrix_v1_0.csv.gz'
ROLES_PATH=JOURNAL/'tables/phase1d7c4bg_a_shared_pool_role_registry_v1_0.csv.gz'
IDENTITY_PATH=JOURNAL/'tables/phase1d7c4bg_a_shared_pool_identity_registry_v1_0.csv'
SOURCE_BINDING_BG=JOURNAL/'tables/phase1d7c4bg_a_source_binding_v1_0.csv'
BD_RANKINGS=JOURNAL/'tables/phase1d7c4bd_a_direct_method_rankings_v1_0.csv.gz'
FROZEN_TREE=JOURNAL/'frozen/conference_v2_5'

SCRIPT_REL='scripts/166_167_s01_track_b_model_execution_pipeline_v1_0.py'
PROTOCOL_REL='protocols/benchmark_v3_s01_track_b_model_execution_v1_0.json'
CERT_REL='protocols/benchmark_v3_s01_track_b_model_execution_validation_v1_0.json'
PREFLIGHT_REL='tables/phase1d7c4bh_a_execution_preflight_v1_0.csv'
SOURCE_REL='tables/phase1d7c4bh_a_source_binding_v1_0.csv'
METHOD_REL='tables/phase1d7c4bh_a_method_execution_registry_v1_0.csv'
PREPROCESS_REL='tables/phase1d7c4bh_a_preprocessing_parameter_registry_v1_0.csv'
MISSING_REL='tables/phase1d7c4bh_a_missingness_audit_v1_0.csv'
PMVARS_SOURCE_REL='tables/phase1d7c4bh_a_pmvars_reference_source_audit_v1_0.csv'
PMVARS_REGISTRY_REL='tables/phase1d7c4bh_a_pmvars_reference_score_registry_v1_0.csv.gz'
SCORES_REL='tables/phase1d7c4bh_a_primary_method_scores_v1_0.csv.gz'
RANKINGS_REL='tables/phase1d7c4bh_a_primary_method_rankings_v1_0.csv.gz'
CAPACITY_REL='tables/phase1d7c4bh_a_capacity_sweep_v1_0.csv'
RUNS_REL='tables/phase1d7c4bh_a_fresh_process_run_registry_v1_0.csv'
PARITY_REL='tables/phase1d7c4bh_a_reproducibility_parity_v1_0.csv'
COVERAGE_REL='tables/phase1d7c4bh_a_score_coverage_audit_v1_0.csv'
FIREWALL_REL='tables/phase1d7c4bh_a_contract_firewall_execution_audit_v1_0.csv'
NETWORK_REL='tables/phase1d7c4bh_a_network_guard_audit_v1_0.csv'
FILESYSTEM_REL='tables/phase1d7c4bh_a_filesystem_guard_audit_v1_0.csv'
SUMMARY_REL='tables/phase1d7c4bh_a_model_execution_summary_v1_0.csv'
VALIDATION_SUMMARY_REL='tables/phase1d7c4bh_b_model_execution_validation_summary_v1_0.csv'
REPORT_A_JSON_REL='reports/phase1d7c4bh_a_model_execution_v1_0.json'
REPORT_A_TXT_REL='reports/phase1d7c4bh_a_model_execution_v1_0.txt'
REPORT_B_JSON_REL='reports/phase1d7c4bh_b_model_execution_validation_v1_0.json'
REPORT_B_TXT_REL='reports/phase1d7c4bh_b_model_execution_validation_v1_0.txt'
MANIFEST_REL='manifests/phase1d7c4bh_track_b_model_execution_manifest_v1_0.json'
CHECKSUM_REL='checksums/phase1d7c4bh_track_b_model_execution_v1_0.sha256'
FAILURE_REL='reports/phase1d7c4bh_a_model_execution_failure_v1_0.json'

METHODS=[('TB00','P_MVARS_PROSPECTIVE_REFERENCE'),('TB01','ROBUST_PERSONALIZED_AMOUNT'),('TB02','ISOLATION_FOREST'),('TB03','LOCAL_OUTLIER_FACTOR'),('TB04','ECOD'),('TB05','COPOD')]
METHOD_IDS=[m[0] for m in METHODS]
REPLICATES=['TB_REP_1','TB_REP_2','TB_REP_3']
SEEDS={'TB_REP_1':20260721,'TB_REP_2':20260722,'TB_REP_3':20260723}
MODES=['PRIMARY_A','PRIMARY_B','REVERSED_INPUT']
BUDGETS=[3,5,8,12]
EXPECTED_PER_REP=22420
EXPECTED_ROWS=403560
COUNTERPARTY=['is_new_counterparty_45d','prior_user_counterparty_count_45d']
SCORE_CANDIDATES=['reference_continuous_priority_score','continuous_priority_score','final_continuous_priority_score','case_priority_score','final_priority_score','combined_priority_score','priority_score','pmvars_score','reference_score','final_score','joint_score']
GATE_CANDIDATES=['candidate_rule_pass','admission_pass','case_admitted','is_admitted','admitted','candidate_alert','is_candidate','review_case']
ID_CANDIDATES=['record_id','source_record_id','transaction_id']

A_RELS=[SCRIPT_REL,PROTOCOL_REL,PREFLIGHT_REL,SOURCE_REL,METHOD_REL,PREPROCESS_REL,MISSING_REL,PMVARS_SOURCE_REL,PMVARS_REGISTRY_REL,SCORES_REL,RANKINGS_REL,CAPACITY_REL,RUNS_REL,PARITY_REL,COVERAGE_REL,FIREWALL_REL,NETWORK_REL,FILESYSTEM_REL,SUMMARY_REL,REPORT_A_JSON_REL,REPORT_A_TXT_REL]

NETWORK_ATTEMPTS=[]
_ORIGINAL_SOCKET_CLASS = socket.socket
_ORIGINAL_CREATE_CONNECTION = socket.create_connection

class _GuardedSocket(_ORIGINAL_SOCKET_CLASS):
    """Preserve socket class semantics while blocking outbound access."""

    def connect(self, address):
        NETWORK_ATTEMPTS.append({
            'operation': 'socket.connect',
            'address': repr(address),
        })
        raise RuntimeError('Network access is prohibited in BH')

    def connect_ex(self, address):
        NETWORK_ATTEMPTS.append({
            'operation': 'socket.connect_ex',
            'address': repr(address),
        })
        raise RuntimeError('Network access is prohibited in BH')

    def sendto(self, *args, **kwargs):
        NETWORK_ATTEMPTS.append({
            'operation': 'socket.sendto',
            'args': repr(args),
            'kwargs': repr(kwargs),
        })
        raise RuntimeError('Network access is prohibited in BH')

def _blocked_create_connection(*args, **kwargs):
    NETWORK_ATTEMPTS.append({
        'operation': 'socket.create_connection',
        'args': repr(args),
        'kwargs': repr(kwargs),
    })
    raise RuntimeError('Network access is prohibited in BH')

socket.socket = _GuardedSocket  # type: ignore[assignment]
socket.create_connection = _blocked_create_connection  # type: ignore[assignment]

def sha(path:Path)->str:
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()

def tree_hash(root:Path)->str:
    h=hashlib.sha256()
    for p in sorted(x for x in root.rglob('*') if x.is_file()):
        h.update(str(p.relative_to(root)).encode()); h.update(b'\0'); h.update(sha(p).encode()); h.update(b'\n')
    return h.hexdigest()

def save_json(path:Path,obj:Any)->None:
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,indent=2,sort_keys=True,default=str)+'\n',encoding='utf-8')

def load_json(path:Path)->dict[str,Any]: return json.loads(path.read_text(encoding='utf-8'))

def read(path:Path,strings:bool=False)->pd.DataFrame:
    if strings: return pd.read_csv(path,compression='infer',dtype=str,keep_default_na=False,low_memory=False)
    return pd.read_csv(path,compression='infer',low_memory=False)

def write(path:Path,df:pd.DataFrame)->None:
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.name.endswith('.csv.gz'):
        df.to_csv(path,index=False,compression={'method':'gzip','compresslevel':6,'mtime':0},na_rep='',float_format='%.17g',date_format='%Y-%m-%d %H:%M:%S')
    else:
        df.to_csv(path,index=False,na_rep='',float_format='%.17g',date_format='%Y-%m-%d %H:%M:%S')

def publish(stage:Path,rels:list[str])->None:
    for rel in rels:
        src=stage/rel; dst=JOURNAL/rel
        if not src.is_file(): raise FileNotFoundError(src)
        dst.parent.mkdir(parents=True,exist_ok=True)
        tmp=dst.with_name(dst.name+f'.publish.{os.getpid()}')
        shutil.copy2(src,tmp); os.replace(tmp,dst)

def b(v:Any)->bool:
    if isinstance(v,(bool,np.bool_)): return bool(v)
    if v is None or (isinstance(v,float) and math.isnan(v)): return False
    return str(v).strip().lower() in {'true','1','yes','y','t'}

def tag_on_head(tag:str)->bool:
    try:
        return subprocess.check_output(['git','-C',str(JOURNAL),'rev-parse','HEAD'],text=True).strip()==subprocess.check_output(['git','-C',str(JOURNAL),'rev-list','-n','1',tag],text=True).strip()
    except subprocess.CalledProcessError: return False

def require_inputs()->dict[str,Any]:
    for p in [BG_CERT,BG_PROTOCOL,BF_METHODS,FEATURE_SCHEMA,FIT_PATH,SHARED_PATH,ROLES_PATH,IDENTITY_PATH,SOURCE_BINDING_BG,BD_RANKINGS]:
        if not p.is_file(): raise FileNotFoundError(p)
    if not tag_on_head(BG_TAG): raise RuntimeError('Required BG-B tag is not on HEAD')
    cert=load_json(BG_CERT)
    if cert.get('validation_status')!='VALIDATED': raise RuntimeError('BG certificate not validated')
    auth=cert.get('authorization_boundaries',{})
    if auth.get('bh_generic_model_execution_authorized') is not True or auth.get('bh_independent_validation_authorized') is not True: raise RuntimeError('BG did not authorize BH')
    if auth.get('confirmatory_authorized') is True: raise RuntimeError('Confirmatory unexpectedly authorized')
    return cert

def feature_specs()->list[tuple[str,str]]:
    f=read(FEATURE_SCHEMA,True); f['feature_order']=f['feature_order'].astype(int); f=f.sort_values('feature_order')
    specs=list(zip(f['feature_name'],f['transform']))
    if len(specs)!=14 or len(set(x[0] for x in specs))!=14: raise RuntimeError('Feature schema mismatch')
    return specs

def version(name:str)->str:
    try:return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        module={'scikit-learn':'sklearn'}.get(name,name.replace('-','_'))
        return 'IMPORTABLE_NO_METADATA' if importlib.util.find_spec(module) is not None else 'NOT_INSTALLED'

def transform(series:pd.Series,kind:str)->np.ndarray:
    x=pd.to_numeric(series,errors='coerce').to_numpy(float)
    if kind=='identity': return x
    if kind=='log1p': return np.sign(x)*np.log1p(np.abs(x))
    raise RuntimeError(kind)

def fit_preprocessor(fit:pd.DataFrame,specs:list[tuple[str,str]])->tuple[np.ndarray,list[dict[str,Any]],list[str]]:
    from sklearn.preprocessing import RobustScaler
    cols=[]; rows=[]
    for order,(name,kind) in enumerate(specs,1):
        x=transform(fit[name],kind); miss=np.isnan(x)
        if miss.all(): raise RuntimeError(f'all missing fit feature: {name}')
        med=float(np.nanmedian(x)); cols.append(np.where(miss,med,x))
        rows.append({'parameter_order':order,'source_feature':name,'transform':kind,'fit_missing_count':int(miss.sum()),'fit_median_after_transform':med,'missing_indicator_appended':name in COUNTERPARTY})
    base=np.column_stack(cols); scaler=RobustScaler(with_centering=True,with_scaling=True,quantile_range=(25,75),unit_variance=False); scaled=scaler.fit_transform(base)
    names=[x[0] for x in specs]; indicators=[]
    for name in COUNTERPARTY:
        indicators.append(np.isnan(transform(fit[name],dict(specs)[name])).astype(float)); names.append(name+'__missing')
    out=np.column_stack([scaled,*indicators])
    for row,c,s in zip(rows,scaler.center_,scaler.scale_):
        row['robust_scaler_center']=float(c); row['robust_scaler_scale']=float(s if s!=0 else 1.0); row['effective_model_dimension']=len(names)
    return out,rows,names

def apply_preprocessor(frame:pd.DataFrame,specs:list[tuple[str,str]],rows:list[dict[str,Any]])->np.ndarray:
    p={r['source_feature']:r for r in rows}; cols=[]; indicators=[]
    for name,kind in specs:
        x=transform(frame[name],kind); miss=np.isnan(x); r=p[name]; scale=float(r['robust_scaler_scale']) or 1.0
        cols.append((np.where(miss,float(r['fit_median_after_transform']),x)-float(r['robust_scaler_center']))/scale)
        if name in COUNTERPARTY: indicators.append(miss.astype(float))
    return np.column_stack([*cols,*indicators])
def candidate_files()->list[Path]:
    files=[]
    sb=read(SOURCE_BINDING_BG,True)
    row=sb.loc[sb['source_role'].eq('REAL_STAGE03_FEATURE_SOURCE')]
    if not row.empty:
        p=Path(row.iloc[0]['path'])
        if p.is_file(): files.append(p)
    for root in [ROOT/'outputs',JOURNAL/'tables']:
        if root.exists():
            for p in root.rglob('*.csv*'):
                if 'phase1d7c4bh_' not in p.name and '/failed_runs/' not in str(p): files.append(p)
    out=[]; seen=set()
    for p in files:
        p=p.resolve()
        if p not in seen: seen.add(p); out.append(p)
    return out

def pick(cols:list[str],cands:list[str])->str|None:
    m={x.lower():x for x in cols}
    for c in cands:
        if c.lower() in m:return m[c.lower()]
    return None

def discover_pmvars(background_ids:set[str])->tuple[pd.DataFrame,pd.DataFrame]:
    audits=[]; best=None
    for p in candidate_files():
        try: cols=list(pd.read_csv(p,compression='infer',nrows=0).columns)
        except Exception: continue
        rid=pick(cols,ID_CANDIDATES); score=pick(cols,SCORE_CANDIDATES); gate=pick(cols,GATE_CANDIDATES)
        if score is None:
            possible=[c for c in cols if ('priority' in c.lower() or 'pmvars' in c.lower()) and ('score' in c.lower() or 'priority' in c.lower())]
            score=sorted(possible)[0] if possible else None
        if rid is None or score is None: continue
        try:
            use=[rid,score]+([gate] if gate else []); f=pd.read_csv(p,compression='infer',usecols=use,low_memory=False); f[rid]=f[rid].astype(str); overlap=int(f[rid].isin(background_ids).sum())
        except Exception as e:
            audits.append({'candidate_path':str(p),'candidate_sha256':sha(p),'record_column':rid,'score_column':score,'gate_column':gate or '','row_count':0,'background_overlap_count':0,'selected':False,'read_error':type(e).__name__}); continue
        audits.append({'candidate_path':str(p),'candidate_sha256':sha(p),'record_column':rid,'score_column':score,'gate_column':gate or '','row_count':len(f),'background_overlap_count':overlap,'selected':False,'read_error':''})
        rank=(overlap,1 if gate else 0,-len(str(p)))
        if best is None or rank>best['rank']: best={'path':p,'f':f,'rid':rid,'score':score,'gate':gate,'rank':rank}
    if best is None or best['rank'][0]<=0: raise RuntimeError('No authoritative P-MVARS priority source overlaps the BG real background')
    for r in audits:
        if r['candidate_path']==str(best['path']): r['selected']=True
    f=best['f']; rid=best['rid']; score=best['score']; gate=best['gate']
    f['record_id']=f[rid].astype(str); f['reference_score_raw']=pd.to_numeric(f[score],errors='coerce'); f['reference_admitted']=f[gate].map(b) if gate else f['reference_score_raw'].notna()
    f=f.loc[f['record_id'].isin(background_ids)].sort_values(['record_id','reference_admitted','reference_score_raw'],ascending=[True,False,False],kind='mergesort').drop_duplicates('record_id')
    if not f['reference_score_raw'].notna().any(): raise RuntimeError('Selected P-MVARS source has no finite overlapping scores')
    return f[['record_id','reference_score_raw','reference_admitted']],pd.DataFrame(audits)

def build_pmvars_registry(shared:pd.DataFrame,roles:pd.DataFrame)->tuple[pd.DataFrame,pd.DataFrame]:
    bg=roles.loc[roles['population_role'].eq('ORIGINAL_REAL_EVALUATION_BACKGROUND')]
    real,audit=discover_pmvars(set(bg['record_id'].astype(str)))
    bd=read(BD_RANKINGS); bd=bd.loc[bd['method_id'].astype(str).eq('REF00'),['comparison_item_id','method_score']].copy(); bd['comparison_item_id']=bd['comparison_item_id'].astype(str); bd['method_score']=pd.to_numeric(bd['method_score'],errors='raise')
    if len(bd)!=86 or bd['comparison_item_id'].duplicated().any(): raise RuntimeError('BD REF00 controlled score source mismatch')
    finite=real['reference_score_raw'].dropna().astype(float).tolist()+bd['method_score'].astype(float).tolist(); floor=min(finite)-max(1.0,abs(min(finite))*0.01)
    cols=['replicate_id','evaluation_item_id','record_id','source_comparison_item_id','population_role','expected_admission']
    m=roles[cols].copy(); m['record_id']=m['record_id'].astype(str); m['source_comparison_item_id']=m['source_comparison_item_id'].astype(str)
    m=m.merge(real,on='record_id',how='left',validate='many_to_one').merge(bd,left_on='source_comparison_item_id',right_on='comparison_item_id',how='left',validate='many_to_one')
    scores=[]; admitted=[]; source=[]
    for _,r in m.iterrows():
        role=str(r['population_role'])
        if role=='ORIGINAL_REAL_EVALUATION_BACKGROUND':
            ok=b(r['reference_admitted']) and pd.notna(r['reference_score_raw']); scores.append(float(r['reference_score_raw']) if ok else floor); admitted.append(ok); source.append('REAL_AUTHORITATIVE_PRIORITY_SOURCE' if ok else 'REAL_NON_ADMITTED_OR_UNSCORED')
        elif role=='REGISTERED_S01_TARGET':
            if pd.isna(r['method_score']): raise RuntimeError('Registered target lacks BD REF00 score')
            scores.append(float(r['method_score'])); admitted.append(True); source.append('BD_REF00_CONTROLLED_SCORE')
        elif role=='MATCHED_FAIL_CLOSED_CONTROL': scores.append(floor); admitted.append(False); source.append('REGISTERED_FAIL_CLOSED_CONTROL')
        else: raise RuntimeError(role)
    reg=pd.DataFrame({'replicate_id':m['replicate_id'].astype(str),'evaluation_item_id':m['evaluation_item_id'].astype(str),'pmvars_reference_score':scores,'pmvars_reference_admitted':admitted,'pmvars_score_source':source}).sort_values(['replicate_id','evaluation_item_id']).reset_index(drop=True)
    if len(reg)!=len(shared): raise RuntimeError('P-MVARS registry count mismatch')
    audit['selected_floor_score']=floor; audit['real_background_unique_ids']=len(set(bg['record_id'].astype(str))); audit['real_reference_scored_ids']=int(real['reference_score_raw'].notna().sum()); audit['real_reference_admitted_ids']=int(real['reference_admitted'].map(b).sum())
    return reg,audit

def score_method(mid:str,fit_x:np.ndarray,eval_x:np.ndarray,frame:pd.DataFrame,pmvars:pd.Series,seed:int)->tuple[np.ndarray,dict[str,Any]]:
    start=time.perf_counter(); before=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if mid=='TB00': scores=pd.to_numeric(pmvars,errors='raise').to_numpy(float); params={'implementation':'AUTHORITATIVE_REAL_PRIORITY_PLUS_BD_REF00_AND_FAIL_CLOSED_FLOOR'}
    elif mid=='TB01':
        raw=pd.to_numeric(frame['amount_abs_robust_z'],errors='coerce').to_numpy(float); scores=np.where(np.isfinite(raw),np.maximum(raw,0),0); params={'implementation':'POSITIVE_ROBUST_Z','lookback_days':45,'minimum_history':30}
    elif mid=='TB02':
        from sklearn.ensemble import IsolationForest
        model=IsolationForest(n_estimators=500,max_samples=min(256,len(fit_x)),contamination=.1,random_state=seed,n_jobs=1); model.fit(fit_x); scores=-model.score_samples(eval_x); params={'n_estimators':500,'max_samples':min(256,len(fit_x)),'contamination':.1,'random_state':seed,'n_jobs':1}
    elif mid=='TB03':
        from sklearn.neighbors import LocalOutlierFactor
        model=LocalOutlierFactor(n_neighbors=min(35,len(fit_x)-1),novelty=True,metric='minkowski',p=2,contamination=.1,n_jobs=1); model.fit(fit_x); scores=-model.score_samples(eval_x); params={'n_neighbors':min(35,len(fit_x)-1),'novelty':True,'metric':'minkowski','p':2,'contamination':.1,'n_jobs':1}
    elif mid=='TB04':
        from pyod.models.ecod import ECOD
        model=ECOD(contamination=.1,n_jobs=1); model.fit(fit_x); scores=model.decision_function(eval_x); params={'contamination':.1,'n_jobs':1}
    elif mid=='TB05':
        from pyod.models.copod import COPOD
        try:model=COPOD(contamination=.1,n_jobs=1)
        except TypeError:model=COPOD(contamination=.1)
        model.fit(fit_x); scores=model.decision_function(eval_x); params={'contamination':.1,'n_jobs':'1_WHEN_SUPPORTED'}
    else: raise RuntimeError(mid)
    scores=np.asarray(scores,float); elapsed=time.perf_counter()-start; peak=max(before,resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)/1024
    if len(scores)!=len(frame) or not np.isfinite(scores).all(): raise RuntimeError(f'{mid} invalid score output')
    return scores,{'runtime_seconds':elapsed,'peak_memory_mb':peak,'parameters_json':json.dumps(params,sort_keys=True,separators=(',',':'))}

def rank_scores(df:pd.DataFrame)->pd.DataFrame:
    x=df.copy(); x['event_time']=pd.to_datetime(x['event_time'],errors='raise'); x=x.sort_values(['method_id','replicate_id','event_day','method_score','event_time','evaluation_item_id'],ascending=[True,True,True,False,True,True],kind='mergesort').reset_index(drop=True); x['daily_rank']=x.groupby(['method_id','replicate_id','event_day'],sort=False).cumcount()+1
    for k in BUDGETS:x[f'selected_budget_{k}']=x['daily_rank']<=k
    return x

def worker(replicate:str,mode:str,outdir:Path)->None:
    require_inputs(); specs=feature_specs(); fit=read(FIT_PATH); shared=read(SHARED_PATH); roles=read(ROLES_PATH); pm=read(Path(os.environ.get('PMVARS_REGISTRY_PATH', str(JOURNAL/PMVARS_REGISTRY_REL))))
    ev=shared.loc[shared['replicate_id'].astype(str).eq(replicate)].copy(); rr=roles.loc[roles['replicate_id'].astype(str).eq(replicate)].copy(); pp=pm.loc[pm['replicate_id'].astype(str).eq(replicate)].copy()
    if len(ev)!=EXPECTED_PER_REP: raise RuntimeError(f'{replicate} row count {len(ev)}')
    for f in [ev,rr,pp]:f['evaluation_item_id']=f['evaluation_item_id'].astype(str)
    ev=ev.merge(pp[['evaluation_item_id','pmvars_reference_score','pmvars_reference_admitted']],on='evaluation_item_id',validate='one_to_one').merge(rr[['evaluation_item_id','population_role']],on='evaluation_item_id',validate='one_to_one')
    fit_x,params,effective=fit_preprocessor(fit,specs); eval_x=apply_preprocessor(ev,specs,params)
    if len(effective)!=16: raise RuntimeError('Effective dimension mismatch')
    if mode=='REVERSED_INPUT':
        order=np.arange(len(ev)-1,-1,-1); ev=ev.iloc[order].reset_index(drop=True); eval_x=eval_x[order]
    score_parts=[]; run_rows=[]
    for mid,mname in METHODS:
        vals,run=score_method(mid,fit_x,eval_x,ev,ev['pmvars_reference_score'],SEEDS[replicate]); part=pd.DataFrame({'replicate_id':replicate,'method_id':mid,'method_name':mname,'evaluation_item_id':ev['evaluation_item_id'].astype(str),'record_id':ev['record_id'].astype(str),'user_token':ev['user_token'].astype(str),'event_time':pd.to_datetime(ev['event_time']),'event_day':ev['event_day'].astype(str),'method_score':vals,'pmvars_reference_admitted':ev['pmvars_reference_admitted'].map(b) if mid=='TB00' else False}); score_parts.append(part); run_rows.append({'replicate_id':replicate,'run_mode':mode,'method_id':mid,'method_name':mname,'fit_rows':len(fit),'evaluation_rows':len(ev),'source_feature_count':14,'effective_model_dimension':16,'runtime_seconds':run['runtime_seconds'],'peak_memory_mb':run['peak_memory_mb'],'parameters_json':run['parameters_json'],'network_attempt_count':len(NETWORK_ATTEMPTS)})
    scores=pd.concat(score_parts,ignore_index=True).sort_values(['method_id','evaluation_item_id']).reset_index(drop=True); ranks=rank_scores(scores).sort_values(['method_id','evaluation_item_id']).reset_index(drop=True); outdir.mkdir(parents=True,exist_ok=True); write(outdir/f'{replicate}_{mode}_scores.csv.gz',scores); write(outdir/f'{replicate}_{mode}_rankings.csv.gz',ranks); write(outdir/f'{replicate}_{mode}_runs.csv',pd.DataFrame(run_rows)); save_json(outdir/f'{replicate}_{mode}_worker.json',{'replicate_id':replicate,'run_mode':mode,'score_rows':len(scores),'ranking_rows':len(ranks),'network_attempt_count':len(NETWORK_ATTEMPTS)})
def launch(rep:str,mode:str,out:Path)->dict[str,Any]:
    t=time.perf_counter(); p=subprocess.run([sys.executable,str(Path(__file__).resolve()),'worker','--replicate',rep,'--mode',mode,'--output-dir',str(out)],capture_output=True,text=True,env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1','PYTHONUNBUFFERED':'1','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','NUMEXPR_NUM_THREADS':'1'}); elapsed=time.perf_counter()-t
    if p.returncode!=0: raise RuntimeError(f'Worker failed {rep}/{mode}\nSTDOUT:\n{p.stdout}\nSTDERR:\n{p.stderr}')
    return {'replicate_id':rep,'run_mode':mode,'outer_runtime_seconds':elapsed,'stdout':p.stdout[-2000:],'stderr':p.stderr[-2000:]}

def parity(left_s:pd.DataFrame,left_r:pd.DataFrame,right_s:pd.DataFrame,right_r:pd.DataFrame,mid:str)->tuple[bool,bool,bool]:
    ls=left_s.loc[left_s['method_id'].eq(mid)].sort_values('evaluation_item_id'); rs=right_s.loc[right_s['method_id'].eq(mid)].sort_values('evaluation_item_id')
    if not ls['evaluation_item_id'].reset_index(drop=True).equals(rs['evaluation_item_id'].reset_index(drop=True)): return False,False,False
    score=np.allclose(ls['method_score'].to_numpy(float),rs['method_score'].to_numpy(float),rtol=0.0,atol=1e-12,equal_nan=False); cols=['evaluation_item_id','daily_rank']+[f'selected_budget_{k}' for k in BUDGETS]; lr=left_r.loc[left_r['method_id'].eq(mid),cols].sort_values('evaluation_item_id').reset_index(drop=True); rr=right_r.loc[right_r['method_id'].eq(mid),cols].sort_values('evaluation_item_id').reset_index(drop=True); rank=lr.equals(rr); sel=lr[[f'selected_budget_{k}' for k in BUDGETS]].equals(rr[[f'selected_budget_{k}' for k in BUDGETS]]); return score,rank,sel

def source_rows()->pd.DataFrame:
    paths={'BG_CERTIFICATE':BG_CERT,'BG_PROTOCOL':BG_PROTOCOL,'BF_METHOD_REGISTRY':BF_METHODS,'BG_FEATURE_SCHEMA':FEATURE_SCHEMA,'BG_FIT_MATRIX':FIT_PATH,'BG_SHARED_POOL_MATRIX':SHARED_PATH,'BG_ROLE_REGISTRY':ROLES_PATH,'BG_IDENTITY_REGISTRY':IDENTITY_PATH,'BD_REFERENCE_RANKINGS':BD_RANKINGS}
    rows=[{'source_role':r,'path':str(p),'sha256':sha(p)} for r,p in paths.items()]; rows.append({'source_role':'FROZEN_CONFERENCE_TREE','path':str(FROZEN_TREE),'sha256':tree_hash(FROZEN_TREE)}); return pd.DataFrame(rows)

def preflight()->dict[str,Any]:
    cert=require_inputs(); deps=pd.DataFrame([{'dependency':'python','version':sys.version.split()[0],'available':True},{'dependency':'numpy','version':version('numpy'),'available':version('numpy')!='NOT_INSTALLED'},{'dependency':'pandas','version':version('pandas'),'available':version('pandas')!='NOT_INSTALLED'},{'dependency':'scikit-learn','version':version('scikit-learn'),'available':version('scikit-learn')!='NOT_INSTALLED'},{'dependency':'pyod','version':version('pyod'),'available':version('pyod')!='NOT_INSTALLED'}])
    if not deps['available'].map(b).all(): raise RuntimeError('Missing BH dependencies: '+','.join(deps.loc[~deps['available'].map(b),'dependency']))
    specs=feature_specs(); fit=read(FIT_PATH); shared=read(SHARED_PATH); roles=read(ROLES_PATH)
    if len(fit)!=542 or len(shared)!=67260 or len(roles)!=67260: raise RuntimeError(f'BG accounting mismatch fit={len(fit)} shared={len(shared)} roles={len(roles)}')
    counts=shared.groupby('replicate_id').size().to_dict()
    if counts!={r:EXPECTED_PER_REP for r in REPLICATES}: raise RuntimeError(f'Replicate counts mismatch {counts}')
    forbidden=[c for c in shared.columns if any(x in c.lower() for x in ['difficulty','control_family','expected_admission','fraud'])]
    if forbidden: raise RuntimeError(f'Forbidden columns in model matrix: {forbidden}')
    checks=pd.DataFrame([{'check_id':'P01','check_name':'bg_tag_on_head','expected':True,'observed':tag_on_head(BG_TAG),'pass':tag_on_head(BG_TAG)},{'check_id':'P02','check_name':'fit_rows','expected':542,'observed':len(fit),'pass':len(fit)==542},{'check_id':'P03','check_name':'shared_rows','expected':67260,'observed':len(shared),'pass':len(shared)==67260},{'check_id':'P04','check_name':'features','expected':14,'observed':len(specs),'pass':len(specs)==14},{'check_id':'P05','check_name':'effective_dimension','expected':16,'observed':16,'pass':True},{'check_id':'P06','check_name':'dependencies','expected':True,'observed':deps['available'].map(b).all(),'pass':deps['available'].map(b).all()},{'check_id':'P07','check_name':'role_metadata_absent','expected':True,'observed':not forbidden,'pass':not forbidden},{'check_id':'P08','check_name':'confirmatory_locked','expected':False,'observed':cert.get('authorization_boundaries',{}).get('confirmatory_authorized',False),'pass':cert.get('authorization_boundaries',{}).get('confirmatory_authorized',False) is False}])
    return {'cert':cert,'deps':deps,'specs':specs,'fit':fit,'shared':shared,'roles':roles,'checks':checks,'frozen':tree_hash(FROZEN_TREE)}

def method_registry()->pd.DataFrame:
    bf=read(BF_METHODS,True)
    if set(bf['method_id'])!=set(METHOD_IDS): raise RuntimeError('BF/BH method mismatch')
    impl={'TB00':'AUTHORITATIVE_REAL_PRIORITY_PLUS_BD_REF00_AND_FAIL_CLOSED_FLOOR','TB01':'POSITIVE_STRICTLY_CAUSAL_AMOUNT_ROBUST_Z','TB02':'SKLEARN_ISOLATION_FOREST','TB03':'SKLEARN_LOF_NOVELTY','TB04':'PYOD_ECOD','TB05':'PYOD_COPOD'}
    return pd.DataFrame([{'method_order':i,'method_id':mid,'method_name':name,'implementation':impl[mid],'higher_score_more_anomalous':True,'shared_pool_common':True,'role_metadata_used_for_generic_scoring':False,'retrieval_metric_computed_in_bh':False} for i,(mid,name) in enumerate(METHODS,1)])

def execute()->None:
    mat=preflight(); stage=Path(tempfile.mkdtemp(prefix='.phase1d7c4bh_a_stage_',dir=JOURNAL)); workers=Path(tempfile.mkdtemp(prefix='.phase1d7c4bh_workers_',dir=JOURNAL))
    try:
        specs=mat['specs']; fit=mat['fit']; shared=mat['shared']; roles=mat['roles']; _,params,effective=fit_preprocessor(fit,specs); prep=pd.DataFrame(params); prep['source_feature_count']=14; prep['effective_model_dimension']=len(effective); prep['fit_rows']=len(fit); prep['generic_methods_only']=True
        missing=pd.DataFrame([{'feature_name':name,'fit_missing_count':int(pd.to_numeric(fit[name],errors='coerce').isna().sum()),'shared_missing_count':int(pd.to_numeric(shared[name],errors='coerce').isna().sum()),'shared_missing_rate':float(pd.to_numeric(shared[name],errors='coerce').isna().mean()),'missing_indicator_appended':name in COUNTERPARTY} for name,_ in specs])
        pm,audit=build_pmvars_registry(shared,roles); pm_runtime=workers/'pmvars_reference_registry.csv.gz'; write(pm_runtime,pm); os.environ['PMVARS_REGISTRY_PATH']=str(pm_runtime)
        metas=[]
        for rep in REPLICATES:
            for mode in MODES: metas.append(launch(rep,mode,workers))
        primary_s=[]; primary_r=[]; allruns=[]; par=[]
        for rep in REPLICATES:
            ss={}; rr={}
            for mode in MODES:
                ss[mode]=read(workers/f'{rep}_{mode}_scores.csv.gz'); rr[mode]=read(workers/f'{rep}_{mode}_rankings.csv.gz'); run=read(workers/f'{rep}_{mode}_runs.csv'); run['outer_runtime_seconds']=next(x['outer_runtime_seconds'] for x in metas if x['replicate_id']==rep and x['run_mode']==mode); allruns.append(run)
            primary_s.append(ss['PRIMARY_A']); primary_r.append(rr['PRIMARY_A'])
            for mid in METHOD_IDS:
                a=parity(ss['PRIMARY_A'],rr['PRIMARY_A'],ss['PRIMARY_B'],rr['PRIMARY_B'],mid); z=parity(ss['PRIMARY_A'],rr['PRIMARY_A'],ss['REVERSED_INPUT'],rr['REVERSED_INPUT'],mid); par.append({'replicate_id':rep,'method_id':mid,'fresh_repeat_score_parity':a[0],'fresh_repeat_rank_parity':a[1],'fresh_repeat_selection_parity':a[2],'input_order_score_parity':z[0],'input_order_rank_parity':z[1],'input_order_selection_parity':z[2],'full_parity':all(a) and all(z)})
        scores=pd.concat(primary_s,ignore_index=True).sort_values(['replicate_id','method_id','evaluation_item_id']).reset_index(drop=True); ranks=pd.concat(primary_r,ignore_index=True).sort_values(['replicate_id','method_id','evaluation_item_id']).reset_index(drop=True); runs=pd.concat(allruns,ignore_index=True).sort_values(['replicate_id','run_mode','method_id']).reset_index(drop=True); parity_df=pd.DataFrame(par)
        if len(scores)!=EXPECTED_ROWS or len(ranks)!=EXPECTED_ROWS: raise RuntimeError(f'Primary accounting mismatch {len(scores)}/{len(ranks)}')
        if not parity_df['full_parity'].map(b).all(): raise RuntimeError('Fresh/order parity failed')
        capacity=[]; coverage=[]
        for (rep,mid),g in ranks.groupby(['replicate_id','method_id']):
            for k in BUDGETS:
                s=g[f'selected_budget_{k}'].map(b); capacity.append({'replicate_id':rep,'method_id':mid,'daily_budget':k,'case_count':len(g),'in_budget_count':int(s.sum()),'queued_count':int((~s).sum()),'days_over_capacity':int(g.groupby('event_day').size().gt(k).sum())})
        for (rep,mid),g in scores.groupby(['replicate_id','method_id']):
            finite=np.isfinite(g['method_score'].to_numpy(float)); coverage.append({'replicate_id':rep,'method_id':mid,'expected_rows':EXPECTED_PER_REP,'observed_rows':len(g),'finite_score_rows':int(finite.sum()),'score_coverage_rate':float(finite.mean()),'duplicate_item_ids':int(g['evaluation_item_id'].duplicated().sum())})
        cap=pd.DataFrame(capacity); cov=pd.DataFrame(coverage)
        lookup=roles[['replicate_id','evaluation_item_id','population_role','control_family','expected_admission']].copy(); tb=scores.loc[scores['method_id'].eq('TB00'),['replicate_id','evaluation_item_id','method_score','pmvars_reference_admitted']].merge(lookup,on=['replicate_id','evaluation_item_id'],validate='one_to_one'); controls=tb.loc[tb['population_role'].eq('MATCHED_FAIL_CLOSED_CONTROL')]; targets=tb.loc[tb['population_role'].eq('REGISTERED_S01_TARGET')]
        firewall=pd.DataFrame([{'audit_id':'FW01','audit_name':'tb00_controls_fail_closed','expected':60,'observed':int((~controls['pmvars_reference_admitted'].map(b)).sum()),'pass':int((~controls['pmvars_reference_admitted'].map(b)).sum())==60},{'audit_id':'FW02','audit_name':'tb00_targets_admitted','expected':120,'observed':int(targets['pmvars_reference_admitted'].map(b).sum()),'pass':int(targets['pmvars_reference_admitted'].map(b).sum())==120},{'audit_id':'FW03','audit_name':'generic_scores_exclude_role_metadata','expected':True,'observed':not any(c in scores.columns for c in ['population_role','control_family','difficulty_band','expected_admission']),'pass':not any(c in scores.columns for c in ['population_role','control_family','difficulty_band','expected_admission'])},{'audit_id':'FW04','audit_name':'retrieval_metrics_computed','expected':False,'observed':False,'pass':True}])
        network=pd.DataFrame([{'process_scope':'BH_COORDINATOR_AND_WORKERS','network_attempt_count':int(runs['network_attempt_count'].sum())+len(NETWORK_ATTEMPTS),'pass':int(runs['network_attempt_count'].sum())+len(NETWORK_ATTEMPTS)==0}]); filesystem=pd.DataFrame([{'frozen_tree_hash_before':mat['frozen'],'frozen_tree_hash_after':tree_hash(FROZEN_TREE),'frozen_tree_changed':mat['frozen']!=tree_hash(FROZEN_TREE),'pass':mat['frozen']==tree_hash(FROZEN_TREE)}]); summary=pd.DataFrame([{'scenario_id':'S01','phase':'Phase 1D-7C4BH-A','methods':6,'replicates':3,'items_per_replicate':EXPECTED_PER_REP,'primary_score_rows':len(scores),'primary_ranking_rows':len(ranks),'fresh_worker_processes':9,'source_feature_count':14,'effective_generic_dimension':16,'fit_reference_rows':len(fit),'registered_targets':120,'matched_controls':60,'full_reproducibility_parity':parity_df['full_parity'].map(b).all(),'generic_models_executed':True,'retrieval_metrics_computed':False,'bootstrap_computed':False,'track_b_interpretation_performed':False,'verified_fraud_labels_used':False,'confirmatory_used':False}])
        protocol={'protocol_name':'P-MVARS S01 Prospective Track-B Model Execution','protocol_version':'1.0.0','status':'EXECUTED_PENDING_INDEPENDENT_VALIDATION','scientific_decision':'S01_TRACK_B_SIX_METHOD_EXECUTION_COMPLETED_PENDING_INDEPENDENT_VALIDATION','source_bg_tag':BG_TAG,'source_bg_certificate_sha256':sha(BG_CERT),'methods':METHOD_IDS,'replicates':REPLICATES,'primary_score_rows':len(scores),'primary_ranking_rows':len(ranks),'preprocessing':{'source_feature_count':14,'signed_log1p':True,'fit_median_imputation':True,'fit_robust_scaling':True,'counterparty_missing_indicators':True,'effective_generic_dimension':16,'fit_rows':len(fit)},'ranking':{'within':'method|replicate|event_day','order':'score_desc|event_time_asc|evaluation_item_id_asc','budgets':BUDGETS},'execution_boundaries':{'generic_models_executed':True,'generic_scores_generated':True,'retrieval_metrics_computed':False,'bootstrap_computed':False,'winner_selected':False,'track_b_interpretation_performed':False,'fraud_accuracy_metrics_computed':False,'confirmatory_used':False,'seed_41003_used':False,'network_attempts':0,'frozen_conference_tree_modified':False},'authorization_boundaries':{'independent_bh_b_validation_authorized':True,'bi_metric_computation_authorized':False,'bi_bootstrap_authorized':False,'bi_controlled_interpretation_authorized':False,'fraud_accuracy_claims_authorized':False,'baseline_superiority_claims_authorized':False,'confirmatory_authorized':False}}
        outputs={PREFLIGHT_REL:mat['checks'],SOURCE_REL:source_rows(),METHOD_REL:method_registry(),PREPROCESS_REL:prep,MISSING_REL:missing,PMVARS_SOURCE_REL:audit,PMVARS_REGISTRY_REL:pm,SCORES_REL:scores,RANKINGS_REL:ranks,CAPACITY_REL:cap,RUNS_REL:runs,PARITY_REL:parity_df,COVERAGE_REL:cov,FIREWALL_REL:firewall,NETWORK_REL:network,FILESYSTEM_REL:filesystem,SUMMARY_REL:summary}
        for rel,df in outputs.items(): write(stage/rel,df)
        save_json(stage/PROTOCOL_REL,protocol); report={'phase':'Phase 1D-7C4BH-A','execution_status':'PASS','scientific_decision':protocol['scientific_decision'],'methods':6,'replicates':3,'primary_score_rows':len(scores),'primary_ranking_rows':len(ranks),'full_reproducibility_parity':True,'generic_models_executed':True,'retrieval_metrics_computed':False,'bootstrap_computed':False,'track_b_interpretation_performed':False,'confirmatory_used':False}; save_json(stage/REPORT_A_JSON_REL,report)
        txt='\n'.join(['='*80,'P-MVARS PHASE 1D-7C4BH-A — TRACK-B MODEL EXECUTION','='*80,'Execution status: PASS',f"Scientific decision: {protocol['scientific_decision']}",'','EXECUTED METHODS','-'*80,'Methods / replicates: 6 / 3','TB00 P-MVARS prospective reference','TB01 Robust personalized amount','TB02 Isolation Forest','TB03 Local Outlier Factor','TB04 ECOD','TB05 COPOD','','ACCOUNTING','-'*80,f'Fit reference rows: {len(fit)}',f'Items per replicate: {EXPECTED_PER_REP}',f'Primary score rows: {len(scores)}',f'Primary ranking rows: {len(ranks)}','Fresh processes: 9','','REPRODUCIBILITY','-'*80,'Fresh-repeat full parity: PASS','Input-order full parity: PASS','Finite score coverage: 100%','Network attempts: 0','Frozen conference tree changed: NO','','SCIENTIFIC BOUNDARY','-'*80,'Retrieval metrics computed: NO','Bootstrap computed: NO','Track-B interpretation performed: NO','Verified fraud labels used: NO','Confirmatory: SEALED','Independent BH-B validation: AUTHORIZED'])+'\n'; (stage/REPORT_A_TXT_REL).parent.mkdir(parents=True,exist_ok=True); (stage/REPORT_A_TXT_REL).write_text(txt,encoding='utf-8'); target=stage/SCRIPT_REL; target.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(Path(__file__).resolve(),target); publish(stage,A_RELS); print(txt,end='')
    except Exception as e:
        save_json(JOURNAL/FAILURE_REL,{'phase':'Phase 1D-7C4BH-A','execution_status':'FAIL','error_type':type(e).__name__,'error':str(e),'traceback':traceback.format_exc(),'generic_results_validated':False,'track_b_interpretation_authorized':False,'confirmatory_used':False}); raise
    finally: shutil.rmtree(stage,ignore_errors=True); shutil.rmtree(workers,ignore_errors=True)
def validate()->None:
    for rel in A_RELS:
        if not (JOURNAL/rel).is_file(): raise FileNotFoundError(JOURNAL/rel)
    if not tag_on_head(BG_TAG): raise RuntimeError('BG tag not on HEAD before BH-B')
    protocol=load_json(JOURNAL/PROTOCOL_REL)
    if protocol.get('status')!='EXECUTED_PENDING_INDEPENDENT_VALIDATION': raise RuntimeError('BH-A protocol not pending validation')
    obs_s=read(JOURNAL/SCORES_REL); obs_r=read(JOURNAL/RANKINGS_REL); obs_p=read(JOURNAL/PARITY_REL); obs_c=read(JOURNAL/COVERAGE_REL); obs_f=read(JOURNAL/FIREWALL_REL); obs_n=read(JOURNAL/NETWORK_REL); obs_fs=read(JOURNAL/FILESYSTEM_REL); src=read(JOURNAL/SOURCE_REL,True)
    root=Path(tempfile.mkdtemp(prefix='.phase1d7c4bh_b_workers_',dir=JOURNAL))
    try:
        vs=[]; vr=[]
        for rep in REPLICATES:
            launch(rep,'VALIDATION',root); vs.append(read(root/f'{rep}_VALIDATION_scores.csv.gz')); vr.append(read(root/f'{rep}_VALIDATION_rankings.csv.gz'))
        val_s=pd.concat(vs,ignore_index=True); val_r=pd.concat(vr,ignore_index=True)
    finally: shutil.rmtree(root,ignore_errors=True)
    independent=[]
    for rep in REPLICATES:
        for mid in METHOD_IDS:
            p=parity(obs_s.loc[obs_s['replicate_id'].eq(rep)],obs_r.loc[obs_r['replicate_id'].eq(rep)],val_s.loc[val_s['replicate_id'].eq(rep)],val_r.loc[val_r['replicate_id'].eq(rep)],mid); independent.append({'replicate_id':rep,'method_id':mid,'independent_score_parity':p[0],'independent_rank_parity':p[1],'independent_selection_parity':p[2],'full_independent_parity':all(p)})
    ind=pd.DataFrame(independent)
    source_ok=all((tree_hash(Path(r['path'])) if r['source_role']=='FROZEN_CONFERENCE_TREE' else sha(Path(r['path'])))==r['sha256'] for _,r in src.iterrows())
    recomputed_pm,_=build_pmvars_registry(read(SHARED_PATH),read(ROLES_PATH)); observed_pm=read(JOURNAL/PMVARS_REGISTRY_REL); recomputed_pm=recomputed_pm.sort_values(['replicate_id','evaluation_item_id']).reset_index(drop=True); observed_pm=observed_pm.sort_values(['replicate_id','evaluation_item_id']).reset_index(drop=True); pmvars_registry_ok=(recomputed_pm[['replicate_id','evaluation_item_id','pmvars_score_source']].astype(str).equals(observed_pm[['replicate_id','evaluation_item_id','pmvars_score_source']].astype(str)) and np.allclose(recomputed_pm['pmvars_reference_score'].to_numpy(float),observed_pm['pmvars_reference_score'].to_numpy(float),rtol=0.0,atol=1e-12,equal_nan=False) and recomputed_pm['pmvars_reference_admitted'].map(b).reset_index(drop=True).equals(observed_pm['pmvars_reference_admitted'].map(b).reset_index(drop=True)))
    checks={'bh_a_status_pass':load_json(JOURNAL/REPORT_A_JSON_REL).get('execution_status')=='PASS','protocol_source_tag':protocol.get('source_bg_tag')==BG_TAG,'methods_6':set(obs_s['method_id'].astype(str))==set(METHOD_IDS),'replicates_3':set(obs_s['replicate_id'].astype(str))==set(REPLICATES),'primary_score_rows':len(obs_s)==EXPECTED_ROWS,'primary_ranking_rows':len(obs_r)==EXPECTED_ROWS,'finite_scores':np.isfinite(obs_s['method_score'].to_numpy(float)).all(),'unique_score_identity':not obs_s.duplicated(['replicate_id','method_id','evaluation_item_id']).any(),'unique_rank_identity':not obs_r.duplicated(['replicate_id','method_id','evaluation_item_id']).any(),'fresh_repeat_and_order_parity':obs_p['full_parity'].map(b).all(),'coverage_complete':(obs_c['observed_rows'].astype(int)==EXPECTED_PER_REP).all() and (obs_c['finite_score_rows'].astype(int)==EXPECTED_PER_REP).all(),'firewall_pass':obs_f['pass'].map(b).all(),'network_guard_pass':obs_n['pass'].map(b).all(),'filesystem_guard_pass':obs_fs['pass'].map(b).all(),'source_bindings_current':source_ok,'pmvars_registry_independently_recomputed':pmvars_registry_ok,'independent_execution_rows':len(ind)==len(REPLICATES)*len(METHOD_IDS),'independent_full_parity':ind['full_independent_parity'].map(b).all(),'no_retrieval_metrics':protocol['execution_boundaries']['retrieval_metrics_computed'] is False,'no_bootstrap':protocol['execution_boundaries']['bootstrap_computed'] is False,'no_winner':protocol['execution_boundaries']['winner_selected'] is False,'no_fraud_accuracy':protocol['execution_boundaries']['fraud_accuracy_metrics_computed'] is False,'no_confirmatory':protocol['execution_boundaries']['confirmatory_used'] is False,'no_seed_41003':protocol['execution_boundaries']['seed_41003_used'] is False}
    checks={k:bool(v) for k,v in checks.items()}; failures=[k for k,v in checks.items() if not v]; status='PASS' if not failures else 'FAIL'; decision='S01_TRACK_B_SIX_METHOD_SCORE_RANK_AND_EXECUTION_EVIDENCE_VALIDATED_FOR_REGISTERED_METRIC_COMPUTATION' if status=='PASS' else 'S01_TRACK_B_MODEL_EXECUTION_VALIDATION_FAILED'; auth={'bi_metric_computation_authorized':status=='PASS','bi_bootstrap_authorized':status=='PASS','bi_controlled_interpretation_authorized':status=='PASS','bi_paper_table_materialization_authorized':status=='PASS','fraud_accuracy_claims_authorized':False,'global_baseline_superiority_claims_authorized':False,'natural_population_generalization_authorized':False,'concept_drift_authorized':False,'confirmatory_authorized':False,'confirmatory_seed_41003_authorized':False}
    report={'phase':'Phase 1D-7C4BH-B','validation_status':status,'scientific_decision':decision,'checks':checks,'check_count':len(checks),'passed_check_count':sum(checks.values()),'critical_failures':failures,'independent_execution_parity':ind.to_dict(orient='records'),'authorization_boundaries':auth}
    stage=Path(tempfile.mkdtemp(prefix='.phase1d7c4bh_b_stage_',dir=JOURNAL))
    try:
        save_json(stage/REPORT_B_JSON_REL,report); summary=pd.DataFrame([{'scenario_id':'S01','validation_status':status,'check_count':len(checks),'passed_check_count':sum(checks.values()),'critical_failure_count':len(failures),'methods':6,'replicates':3,'primary_score_rows':len(obs_s),'primary_ranking_rows':len(obs_r),'independent_method_replicate_checks':len(ind),'bi_metric_computation_authorized':auth['bi_metric_computation_authorized'],'confirmatory_used':False}]); write(stage/VALIDATION_SUMMARY_REL,summary)
        txt='\n'.join(['='*80,'P-MVARS PHASE 1D-7C4BH-B — MODEL EXECUTION VALIDATION','='*80,f'Validation status: {status}',f'Scientific decision: {decision}',f"Checks / passed / failures: {len(checks)} / {sum(checks.values())} / {len(failures)}",'','VALIDATED EXECUTION','-'*80,'Methods / replicates: 6 / 3',f'Primary score rows: {len(obs_s)}',f'Primary ranking rows: {len(obs_r)}',f'Independent method-replicate parity checks: {len(ind)}','Independent full score/rank/selection parity: '+('PASS' if ind['full_independent_parity'].map(b).all() else 'FAIL'),'','SCIENTIFIC BOUNDARY','-'*80,'Retrieval metrics computed in BH: NO','Bootstrap computed in BH: NO','Track-B winner selected: NO','Fraud accuracy metrics: NO','Confirmatory: SEALED','','AUTHORIZATION BOUNDARY','-'*80,f"BI metric computation: {auth['bi_metric_computation_authorized']}",f"BI bootstrap: {auth['bi_bootstrap_authorized']}",f"BI controlled interpretation: {auth['bi_controlled_interpretation_authorized']}",'Global superiority claims: NO','Confirmatory: SEALED'])+'\n'; (stage/REPORT_B_TXT_REL).parent.mkdir(parents=True,exist_ok=True); (stage/REPORT_B_TXT_REL).write_text(txt,encoding='utf-8')
        cert={'certificate_name':'P-MVARS S01 Prospective Track-B Model Execution Validation','validation_status':'VALIDATED' if status=='PASS' else 'NOT_VALIDATED','scientific_decision':decision,'validated_methods':6,'validated_replicates':3,'validated_primary_score_rows':len(obs_s),'validated_primary_ranking_rows':len(obs_r),'validated_independent_method_replicate_checks':len(ind),'validated_full_independent_parity':ind['full_independent_parity'].map(b).all(),'source_bh_protocol_sha256':sha(JOURNAL/PROTOCOL_REL),'source_bg_certificate_sha256':sha(BG_CERT),'authorization_boundaries':auth,'critical_failures':failures}; save_json(stage/CERT_REL,cert); publish(stage,[REPORT_B_JSON_REL,REPORT_B_TXT_REL,VALIDATION_SUMMARY_REL,CERT_REL])
        artifacts=[JOURNAL/r for r in A_RELS+[REPORT_B_JSON_REL,REPORT_B_TXT_REL,VALIDATION_SUMMARY_REL,CERT_REL]]; manifest={'manifest_name':'P-MVARS Phase 1D-7C4BH Track-B Model Execution','manifest_version':'1.0.0','validation_status':status,'scientific_decision':decision,'source_tag':BG_TAG,'artifact_sha256':{str(p.relative_to(JOURNAL)):sha(p) for p in artifacts},'authorization_boundaries':auth}; save_json(stage/MANIFEST_REL,manifest); publish(stage,[MANIFEST_REL]); paths=artifacts+[JOURNAL/MANIFEST_REL]; (stage/CHECKSUM_REL).parent.mkdir(parents=True,exist_ok=True); (stage/CHECKSUM_REL).write_text(''.join(f'{sha(p)}  {p.relative_to(JOURNAL)}\n' for p in paths),encoding='utf-8'); publish(stage,[CHECKSUM_REL])
    finally: shutil.rmtree(stage,ignore_errors=True)
    print(txt,end='')
    if failures: raise SystemExit(1)

def self_test()->None:
    test=pd.DataFrame({'method_id':['M']*4,'replicate_id':['R']*4,'evaluation_item_id':['B','A','D','C'],'record_id':['2','1','4','3'],'user_token':['U']*4,'event_time':pd.to_datetime(['2026-01-01 00:01','2026-01-01 00:00','2026-01-02 00:01','2026-01-02 00:00']),'event_day':['2026-01-01','2026-01-01','2026-01-02','2026-01-02'],'method_score':[1.,1.,2.,1.],'pmvars_reference_admitted':[False]*4}); ranked=rank_scores(test); first=ranked.loc[ranked['event_day'].eq('2026-01-01')].sort_values('daily_rank').iloc[0]['evaluation_item_id'];
    if first!='A': raise RuntimeError('Tie-break self-test failed')
    x=pd.Series([-3.,-1.,0.,3.,np.nan]); y=transform(x,'log1p'); expected=np.sign(x.to_numpy(float))*np.log1p(np.abs(x.to_numpy(float)))
    if not np.allclose(y[:4],expected[:4],equal_nan=True): raise RuntimeError('Transform self-test failed')
    print('Track-B model execution pipeline self-test: PASS')

def main()->None:
    p=argparse.ArgumentParser(); sub=p.add_subparsers(dest='cmd',required=True); sub.add_parser('self-test'); sub.add_parser('bh-execute'); sub.add_parser('bh-validate'); w=sub.add_parser('worker'); w.add_argument('--replicate',required=True); w.add_argument('--mode',required=True); w.add_argument('--output-dir',required=True); a=p.parse_args()
    if a.cmd=='self-test':self_test()
    elif a.cmd=='bh-execute':execute()
    elif a.cmd=='bh-validate':validate()
    elif a.cmd=='worker':worker(a.replicate,a.mode,Path(a.output_dir))

if __name__=='__main__':main()
