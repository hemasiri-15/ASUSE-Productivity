from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import pandas as pd, numpy as np, io
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor, ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
import requests
app=FastAPI(title='ASUSE Productivity Intelligence',version='0.1.0')
app.add_middleware(CORSMiddleware,allow_origins=['*'],allow_methods=['*'],allow_headers=['*'])
DATA=None; MODEL=None; MODEL_META={}
LEAKY={'gva_official','output_official','gva_per_worker_monthly','asinh_gva_per_worker','output_per_worker_monthly','workers_total','period_months','capital_intensity','closed_days_266','acct_months_267'}
@app.get('/api/health')
def health(): return {'status':'ok','model_trained':MODEL is not None,'dataset_loaded':DATA is not None,'model':MODEL_META}
@app.post('/api/data/upload')
async def upload(file:UploadFile=File(...)):
 global DATA,MODEL,MODEL_META
 if not file.filename.lower().endswith(('.csv','.xlsx')): raise HTTPException(400,'Upload CSV or Excel.')
 try:
  raw=await file.read(); d=pd.read_csv(io.BytesIO(raw)) if file.filename.lower().endswith('.csv') else pd.read_excel(io.BytesIO(raw))
  if d.empty: raise ValueError('Empty dataset')
  DATA=d; MODEL=None; MODEL_META={}
  return {'rows':len(d),'columns':list(d.columns),'filename':file.filename,'preview':d.head(8).replace({np.nan:None}).to_dict('records')}
 except Exception as e: raise HTTPException(400,str(e))
@app.get('/api/data/status')
def status():
 if DATA is None:return {'loaded':False}
 return {'loaded':True,'rows':len(DATA),'columns':list(DATA.columns),'missing':DATA.isna().sum().to_dict(),'preview':DATA.head(8).replace({np.nan:None}).to_dict('records')}
class TrainRequest(BaseModel): target:str; model_type:str='hist_gradient_boosting'; excluded:list[str]=[]
@app.post('/api/model/train')
def train(req:TrainRequest):
 global MODEL,MODEL_META
 if DATA is None: raise HTTPException(400,'Upload a dataset first.')
 if req.target not in DATA.columns: raise HTTPException(400,'Target column not found.')
 d=DATA.copy().replace([np.inf,-np.inf],np.nan); y=pd.to_numeric(d[req.target],errors='coerce'); d=d.loc[y.notna()]; y=y.loc[y.notna()]
 cols=[c for c in d.columns if c!=req.target and c not in req.excluded and c not in LEAKY]
 X=d[cols]; cols=[c for c in cols if not (X[c].dtype=='object' and X[c].nunique()>max(100,len(X)*.2))]; X=X[cols]
 cat=[c for c in X.columns if X[c].dtype=='object' or str(X[c].dtype)=='category' or X[c].dtype=='bool']; num=[c for c in X.columns if c not in cat]
 prep=ColumnTransformer([('num',Pipeline([('imp',SimpleImputer(strategy='median')),('scale',StandardScaler())]),num),('cat',Pipeline([('imp',SimpleImputer(strategy='most_frequent')),('onehot',OneHotEncoder(handle_unknown='ignore',max_categories=40))]),cat)])
 if req.model_type=='ridge': est=Ridge(alpha=10)
 elif req.model_type=='random_forest': est=RandomForestRegressor(n_estimators=250,min_samples_leaf=3,n_jobs=-1,random_state=42)
 elif req.model_type=='extra_trees': est=ExtraTreesRegressor(n_estimators=250,min_samples_leaf=3,n_jobs=-1,random_state=42)
 else: est=HistGradientBoostingRegressor(max_iter=250,learning_rate=.06,max_leaf_nodes=31,l2_regularization=5,random_state=42)
 MODEL=Pipeline([('prep',prep),('model',est)]); Xtr,Xv,ytr,yv=train_test_split(X,y,test_size=.2,random_state=42); MODEL.fit(Xtr,ytr); pred=MODEL.predict(Xv)
 MODEL_META={'target':req.target,'model_type':req.model_type,'n':len(d),'features':cols,'categorical':cat,'numeric':num,'validation':{'rmse':float(mean_squared_error(yv,pred)**.5),'mae':float(mean_absolute_error(yv,pred)),'r2':float(r2_score(yv,pred))},'note':'Random row holdout. For survey data, use grouped/cluster-aware and survey-design-aware validation; this generic fit is not a substitute.'}
 return MODEL_META
@app.post('/api/model/predict')
def predict(payload:dict):
 if MODEL is None: raise HTTPException(400,'Train a model first.')
 try:
  frame=pd.DataFrame([payload]);
  for c in MODEL_META['features']:
   if c not in frame: frame[c]=np.nan
  return {'prediction':float(MODEL.predict(frame[MODEL_META['features']])[0]),'target':MODEL_META['target']}
 except Exception as e: raise HTTPException(400,str(e))
@app.get('/api/live/india')
def live_india():
 indicators={'NY.GDP.MKTP.KD.ZG':'GDP growth (annual %)','SL.UEM.TOTL.ZS':'Unemployment rate (%)','NV.AGR.TOTL.ZS':'Agriculture value added (%)','NV.IND.TOTL.ZS':'Industry value added (%)','NV.SRV.TOTL.ZS':'Services value added (%)','FP.CPI.TOTL.ZG':'Inflation, consumer prices (%)'}; out=[]
 for code,label in indicators.items():
  try:
   r=requests.get(f'https://api.worldbank.org/v2/country/IND/indicator/{code}?format=json&per_page=8',timeout=6); r.raise_for_status(); vals=r.json()[1]; v=next((x for x in vals if x.get('value') is not None),None)
   if v: out.append({'indicator':label,'value':v['value'],'year':v['date'],'source':'World Bank API','code':code})
  except Exception: pass
 return {'indicators':out,'source':'World Bank API','updated_at':pd.Timestamp.utcnow().isoformat(),'message':'Values are retrieved from World Bank API when available. Indicator updates may lag national releases.'}
@app.get('/api/insights')
def insights():
 if DATA is None:return {'loaded':False}
 d=DATA.copy(); return {'loaded':True,'rows':len(d),'columns':len(d.columns),'missing_total':int(d.isna().sum().sum()),'numeric':d.select_dtypes(include=np.number).describe().replace({np.nan:None}).to_dict(),'categorical':{c:d[c].astype(str).value_counts().head(20).to_dict() for c in d.select_dtypes(exclude=np.number).columns[:12]}}


from research_model import router as research_model_router
app.include_router(research_model_router)
