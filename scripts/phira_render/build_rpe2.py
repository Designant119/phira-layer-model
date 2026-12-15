"""build_rpe2: 把 beat/type/x/tail 的 csv 写成 phira-render 能读的 RPE chart.json (BPM/时长可传)"""
import json, os, sys, shutil
import pandas as pd, numpy as np
TYPE_MAP={'Tap':1,'Hold':2,'Drag':3,'Flick':4}
def frac_encode(b):
    bar=int(np.floor(b+1e-9)); frac=b-bar
    num=int(round(frac*96)); den=96
    while num and num%2==0 and den%2==0: num//=2; den//=2
    return [bar,num,den if num else 1]
def _ev(kind,start,end):
    e={'easingLeft':0.0,'easingRight':1.0,'easingType':1,'end':end,'endTime':[99999,0,1],'linkgroup':0,'start':start,'startTime':[0,0,1]}
    if kind!='spd': e['easingType']=1
    return e
def build(csv_path,out_dir,name,bpm,dur,level='IN Lv.15',scale=84.0):
    df=pd.read_csv(csv_path)
    if 'tail_beat' in df.columns: df['tail']=df['tail_beat'].fillna(df['beat']+0.35)
    else: df['tail']=df['beat']+0.35
    notes=[]
    for _,r in df.iterrows():
        notes.append({'above':1,'alpha':255,'color':[255,255,255],'endTime':frac_encode(float(r['tail'])),'isFake':0,
            'judgeArea':1.0,'positionX':float(r['x'])*scale,'size':1.0,'speed':1.0,
            'startTime':frac_encode(float(r['beat'])),'type':TYPE_MAP.get(r['type'],1),'visibleTime':999999.0,'yOffset':0.0})
    line={'Group':0,'Name':'Untitled','Texture':'line.png',
        'alphaControl':[{'alpha':1.0,'easing':1,'x':0.0},{'alpha':1.0,'easing':1,'x':9999999.0}],
        'anchor':[0.5,0.5],'bpmfactor':1.0,
        'eventLayers':[{'alphaEvents':[_ev('alpha',255,255)],'moveXEvents':[_ev('mv',0.0,0.0)],'moveYEvents':[_ev('mv',0.0,0.0)],
                        'rotateEvents':[_ev('mv',0.0,0.0)],'speedEvents':[_ev('spd',11.0,11.0)]}],
        'extended':{'inclineEvents':[{'bezier':0,'bezierPoints':[0.0,0.0,0.0,0.0],'easingLeft':0.0,'easingRight':1.0,'easingType':0,
                    'end':0.0,'endTime':[1,0,1],'linkgroup':0,'start':0.0,'startTime':[0,0,1]}]},
        'father':-1,'isCover':1,'isGif':False,'notes':notes,'numOfNotes':len(notes),
        'posControl':[{'easing':1,'pos':1.0,'x':0.0},{'easing':1,'pos':1.0,'x':9999999.0}],'rotateWithFather':True,
        'sizeControl':[{'easing':1,'size':1.0,'x':0.0},{'easing':1,'size':1.0,'x':9999999.0}],
        'skewControl':[{'easing':1,'skew':0.0,'x':0.0},{'easing':1,'skew':0.0,'x':9999999.0}],
        'yControl':[{'easing':1,'x':0.0,'y':1.0},{'easing':1,'x':9999999.0,'y':1.0}],'zOrder':0}
    chart={'BPMList':[{'bpm':bpm,'startTime':[0,0,1]}],
        'META':{'RPEVersion':170,'background':'bg.png','charter':'zcode','composer':'','duration':dur,'id':name,
                'illustration':'','level':level,'name':name,'offset':0,'song':'music.mp3'},
        'chartTime':dur*1000,'judgeLineGroup':['Untitled'],'judgeLineList':[line],'multiLineString':'','multiScale':1.0,'xybind':False}
    os.makedirs(out_dir,exist_ok=True)
    json.dump(chart,open(os.path.join(out_dir,'chart.json'),'w'),ensure_ascii=False)
    print('wrote',out_dir,len(notes),'notes')
if __name__=='__main__':
    a=sys.argv; build(a[1],a[2],a[3],float(a[4]),float(a[5]),a[6] if len(a)>6 else 'IN Lv.15')
