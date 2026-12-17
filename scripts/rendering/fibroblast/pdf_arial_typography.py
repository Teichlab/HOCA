from pathlib import Path
import os

HOCA_REPO = Path(os.environ.get("HOCA_REPO", Path.cwd())).expanduser().resolve()
HOCA_DATA = Path(os.environ.get("HOCA_DATA", HOCA_REPO / "data")).expanduser().resolve()
HOCA_OUTPUT = Path(os.environ.get("HOCA_OUTPUT", HOCA_REPO / "results")).expanduser().resolve()

import sys,io,json,math,hashlib,copy,collections
import numpy as np
from pypdf import PdfReader
import pypdf.generic._base as pdf_base
pdf_base.FLOAT_WRITE_PRECISION = 16
from pypdf.generic import ContentStream,DecodedStreamObject,FloatObject,NameObject
from fontTools.ttLib import TTFont
N = HOCA_OUTPUT / 'typography'
import pymupdf as fitz
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from hoca_figure_fonts import get_arial_fonts
resolved_fonts = get_arial_fonts()
FONTS = {}
for name, style in [('Arial.TTF', (False, False)), ('Arialbd.TTF', (True, False)), ('Ariali.TTF', (False, True)), ('Arialbi.TTF', (True, True))]:
 f = TTFont(resolved_fonts[style])
 FONTS[name] = (f, f.getBestCmap(), f['head'].unitsPerEm)
GLYPHS={}

def matrix(values):
 a,b,c,d,e,f=map(float,values)
 return np.array([[a,c,e],[b,d,f],[0,0,1]],float)
def array(m):return [float(m[0,0]),float(m[1,0]),float(m[0,1]),float(m[1,1]),float(m[0,2]),float(m[1,2])]
def transform(points,m):return (m@np.column_stack([points,np.ones(len(points))]).T).T[:,:2]
def content(ops,reader):
 obj=DecodedStreamObject()
 obj.set_data(b'')
 cs=ContentStream(obj,reader)
 cs.operations=ops
 return cs.get_data()
def raw_object(obj):
 b=io.BytesIO()
 obj.write_to_stream(b)
 return b.getvalue().decode('latin1')
def font_box(name,char):
 low=name.lower()
 bold='bold' in low or 'arialbd' in low
 italic='italic' in low or 'oblique' in low
 key=('Arialbi.TTF' if italic else 'Arialbd.TTF') if bold else ('Ariali.TTF' if italic else 'Arial.TTF')
 cached=(key,char)
 if cached in GLYPHS:return GLYPHS[cached]
 font,cmap,units=FONTS[key]
 gname=cmap.get(ord(char))
 if not gname:return None
 g=font['glyf'][gname]
 if not hasattr(g,'xMin') or g.xMin==g.xMax or g.yMin==g.yMax:result=None
 else:result=np.array([[g.xMin,g.yMin],[g.xMax,g.yMin],[g.xMax,g.yMax],[g.xMin,g.yMax]],float)/units
 GLYPHS[cached]=result
 return result

def oriented_rectangle(points,direction):
 d=np.asarray(direction,float)
 d=d/np.linalg.norm(d)
 n=np.array([-d[1],d[0]])
 u=points@d
 v=points@n
 return np.array([d*u.min()+n*v.min(),d*u.max()+n*v.min(),d*u.max()+n*v.max(),d*u.min()+n*v.max()])
def polygon_gap(a,b,pad=.18):
 best=None
 for poly in [a,b]:
  for j in [0,1]:
   edge=poly[(j+1)%4]-poly[j]
   axis=np.array([-edge[1],edge[0]])
   if np.linalg.norm(axis)<1e-9:continue
   axis=axis/np.linalg.norm(axis)
   u=a@axis
   v=b@axis
   depth=min(u.max(),v.max())-max(u.min(),v.min())+pad
   if depth<=0:return None
   if best is None or depth<best[0]:
    sign=1 if (a.mean(axis=0)-b.mean(axis=0))@axis>=0 else -1
    best=(depth,axis*sign)
 return best

def polygon(record):
 return (record['poly']-record['pivot'])*record['factor']+record['pivot']+record['shift']
def constrain(record):
 p=polygon(record)
 x0,y0,x1,y1=record['clip']
 offset=np.array([max(0,x0-p[:,0].min())-max(0,p[:,0].max()-x1),max(0,y0-p[:,1].min())-max(0,p[:,1].max()-y1)])
 record['shift']+=offset
 limit=1.3 if record['text'].strip().replace('.','').replace('-','').replace('%','').isdigit() else 5.0
 record['shift']=np.clip(record['shift'],-limit,limit)

def fit_records(records):
 changed=[i for i,r in enumerate(records) if abs(r['factor']-1)>1e-6]
 baseline=set()
 for i in range(len(records)):
  for j in range(i):
   if records[i]['page']==records[j]['page'] and polygon_gap(records[i]['poly'],records[j]['poly'],0) is not None:baseline.add((j,i))
 for outer in range(30):
  for r in records:
   r['shift']=np.zeros(2)
   if abs(r['factor']-1)>1e-6:constrain(r)
  for step in range(80):
   collisions=[]
   for i in changed:
    r=records[i]
    for j,s in enumerate(records):
     if j==i or r['page']!=s['page'] or (min(i,j),max(i,j)) in baseline:continue
     gap=polygon_gap(polygon(r),polygon(s))
     if gap is None:continue
     depth,direction=gap
     if j in changed and j<i:continue
     collisions.append((i,j))
     share=.52 if j in changed else 1.02
     r['shift']+=direction*(depth+.04)*share
     constrain(r)
     if j in changed:
         s['shift']-=direction*(depth+.04)*share
         constrain(s)
   if not collisions:break
  bad=set()
  for i in changed:
   r=records[i]
   p=polygon(r)
   x0,y0,x1,y1=r['clip']
   if p[:,0].min()<x0-.15 or p[:,0].max()>x1+.15 or p[:,1].min()<y0-.15 or p[:,1].max()>y1+.15:bad.add(i)
   for j,s in enumerate(records):
    if j==i or r['page']!=s['page'] or (min(i,j),max(i,j)) in baseline:continue
    if polygon_gap(p,polygon(s),.02) is not None:bad.add(i)
  if not bad:break
  keys={records[i]['font_group'] for i in bad}
  progress=False
  for r in records:
   if r['font_group'] in keys and r['factor']>1.0001:
    target=max(r['old_size'],r['old_size']*r['factor']-.12)
    r['factor']=target/r['old_size']
    progress=True
  if not progress:break
 for i in changed:
  r=records[i]
  if r['factor']<=1.00001:
      r['factor']=1
      r['shift']=np.zeros(2)
 return baseline

def inspect_pdf(path):
 doc=fitz.open(path)
 for page in doc:
  ids=page.get_contents()
  if len(ids)>1:
   merged=b'\n'.join(doc.xref_stream(x) for x in ids)
   xref=doc.get_new_xref()
   doc.update_object(xref,'<<>>')
   doc.update_stream(xref,merged)
   page.set_contents(xref)
 normalized=N/'frozen_pdf'/('normalized_'+hashlib.sha256(Path(path).read_bytes()).hexdigest()[:18]+'.pdf')
 normalized.parent.mkdir(parents=True,exist_ok=True)
 if not normalized.exists():doc.save(normalized,garbage=0,deflate=False)
 doc.close()
 doc=fitz.open(normalized)
 reader=PdfReader(normalized)
 pages=len(doc)
 scratch=doc.new_page(width=1000,height=1000)
 scratch_id=scratch.xref
 scratch_stream=doc.get_new_xref()
 doc.update_object(scratch_stream,'<<>>')
 doc.update_stream(scratch_stream,b'')
 scratch.set_contents(scratch_stream)
 records=[]
 streams={}
 seen=[]
 state_ops={b'Tf',b'Tc',b'Tw',b'Tz',b'TL',b'Tr',b'Ts'}
 graphics={b'q',b'Q',b'cm',b'gs'}
 restore_ops=state_ops|{b'rg',b'RG',b'g',b'G',b'k',b'K',b'CS',b'cs',b'SC',b'SCN',b'sc',b'scn',b'gs',b'w',b'J',b'j',b'M',b'd',b'ri',b'i',b'cm'}
 def walk(xref,resources,outer,page_index,clip,box,depth=0):
  nonlocal scratch
  if depth>10:raise RuntimeError('Form recursion too deep')
  obj=DecodedStreamObject()
  obj.set_data(doc.xref_stream(xref))
  ops=ContentStream(obj,reader).operations
  if xref not in streams:streams[xref]={'operations':ops,'reader':reader}
  ctm=np.eye(3)
  stack=[]
  prefix=[]
  text_state={}
  index=0
  qstack=[]
  qmatch={}
  for ii,(_,oo) in enumerate(ops):
   if oo==b'q':qstack.append(ii)
   elif oo==b'Q' and qstack:qmatch[qstack.pop()]=ii
  while index<len(ops):
   args,op=ops[index]
   if op==b'BT':
    end=index+1
    while end<len(ops) and ops[end][1]!=b'ET':end+=1
    if end==len(ops):raise ValueError('Unterminated PDF text')
    block=ops[index:end+1]
    group_start=index
    group_end=end
    group_prefix=prefix
    group_ctm=ctm.copy()
    grouped=False
    if stack:
     gs=stack[-1][2]
     ge=qmatch.get(gs,-1)
     candidate=ops[gs:ge+1]
     pure=len([1 for aa,oo in candidate if oo==b'BT'])==1
     pure=pure and not any(oo in {b'm',b'l',b'c',b'v',b'y',b're',b'S',b's',b'f',b'f*',b'B',b'B*',b'b',b'b*'} for aa,oo in candidate)
     pure=pure and all(str(aa[0]).startswith('/F') for aa,oo in candidate if oo==b'Do')
     if pure:
      group_start=gs
      group_end=ge
      group_prefix=stack[-1][3]
      group_ctm=stack[-1][0]
      grouped=True
    initial=list(text_state.values())
    for aa,oo in block:
     if oo in state_ops:text_state[oo]=(aa,oo)
    doc.xref_set_key(scratch_id,'Resources',raw_object(resources))
    b=list(map(float,box))
    if b[2]<=b[0] or b[3]<=b[1]:
        index=end+1
        continue
    scratch.set_mediabox(fitz.Rect(b))
    isolated=group_prefix+[((),b'BT')]+initial+[((),b'ET')]+ops[group_start:group_end+1]
    doc.update_stream(scratch_stream,content(isolated,reader))
    scratch=doc[-1]
    values=scratch.get_text('rawdict',flags=fitz.TEXTFLAGS_RAWDICT & ~fitz.TEXT_PRESERVE_IMAGES)
    pts=[]
    spans=[]
    text_parts=[]
    first_direction=None
    inv=~scratch.transformation_matrix
    for bk in values['blocks']:
     for line in bk.get('lines',[]):
      direction=np.array(line['dir'],float)
      if first_direction is None:
       p0=fitz.Point(0,0)*inv
       p1=fitz.Point(*direction)*inv
       first_direction=np.array([p1.x-p0.x,p1.y-p0.y])
      line_text=''
      for span in line['spans']:
       spans.append(span)
       for ch in span['chars']:
        line_text+=ch['c']
        gb=font_box(span['font'],ch['c'])
        if gb is None:continue
        origin=np.array(ch['origin'])
        d=direction
        n=np.array([d[1],-d[0]])
        points=origin+(gb[:,0,None]*d+gb[:,1,None]*n)*span['size']
        native=[]
        for x,y in points:
         q=fitz.Point(float(x),float(y))*inv
         native.append([q.x,q.y])
        pts.extend(native)
      if line_text.strip():text_parts.append(line_text.strip())
    if grouped:
     for drawing in scratch.get_drawings():
      rect=drawing['rect']
      for pt in [rect.tl,rect.tr,rect.br,rect.bl]:
       q=pt*inv
       pts.append([q.x,q.y])
    if pts and spans:
     points=np.asarray(pts)
     native_poly=oriented_rectangle(points,first_direction)
     world=transform(native_poly,outer)
     scales=np.linalg.svd(outer[:2,:2],compute_uv=False)
     font_size=max(s['size'] for s in spans)*math.sqrt(abs(np.linalg.det(outer[:2,:2])))
     restore=[]
     for aa,oo in ([] if grouped else block):
      if oo in restore_ops:restore.append((aa,oo))
      if oo==b'TD':restore.append(([FloatObject(-float(aa[1]))],b'TL'))
      if oo==b'"':restore.extend([([aa[0]],b'Tw'),([aa[1]],b'Tc')])
     records.append({'xref':xref,'start':group_start,'end':group_end,'page':page_index,'text':' '.join(text_parts),
                     'old_size':font_size,'native_poly':native_poly,'poly':world,'pivot':world.mean(axis=0),
                     'ctm':group_ctm.copy(),'grouped_artist':grouped,'outer':outer.copy(),'clip':clip.copy(),'restore':restore,
                     'factor':1.0,'shift':np.zeros(2),'font':spans[0]['font']})
    index=end+1
    continue
   if op==b'q':stack.append((ctm.copy(),text_state.copy(),index,list(prefix)))
   elif op==b'Q':
    if stack:
     popped=stack.pop()
     ctm,text_state=popped[:2]
   elif op==b'cm':ctm=ctm@matrix(args)
   if op in graphics:prefix.append((args,op))
   if op==b'Do':
    xobjects=resources.get('/XObject',{})
    form=xobjects.get(args[0])
    if form is not None:
     reference=form
     form=form.get_object()
     if form.get('/Subtype')=='/Form':
      fx=reference.idnum
      fr=form.get('/Resources',resources).get_object()
      fm=matrix(form.get('/Matrix',[1,0,0,1,0,0]))
      fb=list(map(float,form['/BBox']))
      o=outer@ctm@fm
      corners=transform(np.array([[fb[0],fb[1]],[fb[2],fb[1]],[fb[2],fb[3]],[fb[0],fb[3]]]),o)
      limits=np.array([corners[:,0].min(),corners[:,1].min(),corners[:,0].max(),corners[:,1].max()])
      clipped=np.array([max(clip[0],limits[0]),max(clip[1],limits[1]),min(clip[2],limits[2]),min(clip[3],limits[3])])
      walk(fx,fr,o,page_index,clipped,fb,depth+1)
   index+=1
 for pi in range(pages):
  p=doc[pi]
  rp=reader.pages[pi]
  outer=matrix(p.transformation_matrix)
  if p.rotation:outer=matrix(p.rotation_matrix)@outer
  media=rp.mediabox
  box=[float(media.left),float(media.bottom),float(media.right),float(media.top)]
  clip=np.array([.25,.25,p.rect.width-.25,p.rect.height-.25])
  for xref in p.get_contents():walk(xref,rp['/Resources'].get_object(),outer,pi,clip,box)
 doc.delete_page(pages)
 return normalized,doc,reader,records,streams

def update_pdf(source,destination,panel='',target_size=5.5):
 normalized,doc,reader,records,streams=inspect_pdf(source)
 occurrences=collections.Counter((r['xref'],r['start']) for r in records)
 for r in records:
  fs=r['old_size']
  text=r['text'].strip()
  target=fs
  if fs<target_size:
   target=target_size
   if panel.startswith('ExtendedData1a') or panel.startswith('ExtendedData1b'):target=min(target_size,5.2)
   if panel.startswith('Figure2b'):
    target=fs if fs<4.6 else min(5.3,max(5.0,fs))
   if panel.startswith('ExtendedData6b'):target=2.5 if fs<3 else (4.3 if fs<4 else 5.5)
   if panel=='Figure3b' and abs(fs-4.2)<.01:target=fs
   if panel=='ExtendedData5b' and abs(fs-5.3)<.01:target=fs
   if panel=='Figure3i' and text.replace('.','').isdigit():target=min(target,4.5)
   if panel=='Figure5k' and text in ['ductal-rich','top Caries z','overlap']:target=min(target,4.6)
   if text and all(c in '* \u2217' for c in text):target=min(target,max(fs,2.5))
  r['factor']=target/fs
  angle=math.degrees(math.atan2((r['poly'][1]-r['poly'][0])[1],(r['poly'][1]-r['poly'][0])[0]))
  r['font_group']=(r['page'],round(fs*2)/2,round(angle/15)*15,round(target,1))
  if occurrences[(r['xref'],r['start'])]>1:r['factor']=1
 for r in records:
  angle=math.degrees(math.atan2((r['poly'][1]-r['poly'][0])[1],(r['poly'][1]-r['poly'][0])[0]))
  peers=[s for s in records if s['page']==r['page'] and abs(s['old_size']-r['old_size'])<.3 and abs(math.degrees(math.atan2((s['poly'][1]-s['poly'][0])[1],(s['poly'][1]-s['poly'][0])[0]))-angle)<2]
  bounds=[r['poly'][:,0].min(),r['poly'][:,0].max(),r['poly'][:,1].min(),r['poly'][:,1].max()]
  scores=[]
  for axis in range(4):
   values=[([s['poly'][:,0].min(),s['poly'][:,0].max(),s['poly'][:,1].min(),s['poly'][:,1].max()])[axis] for s in peers]
   score=sum(abs(v-bounds[axis])<.65 for v in values)
   scores.append(score)
  best=max(range(4),key=lambda a:(scores[a],a==1,a==2))
  if scores[best]>=3:
   if best in [0,1]:r['pivot'][0]=bounds[best]
   else:
    r['pivot'][1]=bounds[best]
    if abs(angle)%90>2:
     vertices=r['poly'][np.abs(r['poly'][:,1]-bounds[best])<1e-5]
     if len(vertices)==1:r['pivot']=vertices[0].copy()
 for r in records:
  if panel=='Figure5k' and r['text'] in ['ductal-rich','top Caries z','overlap']:r['pivot'][0]=r['poly'][:,0].min()
 baseline=fit_records(records)
 changes=collections.defaultdict(list)
 diagnostics=[]
 for r in records:
  if abs(r['factor']-1)<1e-5:continue
  center=transform(r['pivot'][None,:],np.linalg.inv(r['outer']))[0]
  delta=(np.linalg.inv(r['outer'])@np.r_[r['shift'],0])[:2]
  local=transform(center[None,:],np.linalg.inv(r['ctm']))[0]
  shift=(np.linalg.inv(r['ctm'])@np.r_[delta,0])[:2]
  f=r['factor']
  cm=[f,0,0,f,(1-f)*local[0]+shift[0],(1-f)*local[1]+shift[1]]
  changes[r['xref']].append({'start':r['start'],'end':r['end'],'cm':cm,'restore':r['restore']})
  diagnostics.append({'xref':r['xref'],'start':r['start'],'text':r['text'],'old_size':r['old_size'],
                      'new_size':r['old_size']*f,'old_polygon_pt':r['poly'].tolist(),'new_polygon_pt':polygon(r).tolist(),'dx_pt':r['shift'][0],'dy_pt':r['shift'][1]})
 serial=[]
 for xref,items in changes.items():
  original=streams[xref]['operations']
  ops=list(original)
  source_stream_sha=hashlib.sha256(doc.xref_stream(xref)).hexdigest()
  for item in sorted(items,key=lambda x:x['start'],reverse=True):
   after=[([],b'Q')]
   if item['restore']:after+=[([],b'BT')]+item['restore']+[([],b'ET')]
   ops[item['end']+1:item['end']+1]=after
   ops[item['start']:item['start']]=[([],b'q'),([FloatObject(v) for v in item['cm']],b'cm')]
  original_hash=hashlib.sha256(content(original,reader)).hexdigest()
  doc.update_stream(xref,content(ops,reader))
  packed=[]
  for item in items:
   restore=content(item['restore'],reader).decode('latin1')
   packed.append({'start':item['start'],'end':item['end'],'cm':item['cm'],'restore_pdf':restore})
  serial.append({'xref':xref,'source_stream_sha256':source_stream_sha,'original_operations_SHA256':original_hash,'changes':packed})
 destination=Path(destination)
 destination.parent.mkdir(parents=True,exist_ok=True)
 if destination.exists():destination.unlink()
 doc.save(destination,garbage=0,deflate=True)
 doc.close()
 plan={'source':str(normalized),'source_SHA256':hashlib.sha256(normalized.read_bytes()).hexdigest(),'panel':panel,'streams':serial,'text_changes':diagnostics,'total_text_blocks':len(records),'changed_text_blocks':len(diagnostics),'canvas_unchanged':True,'scientific_drawing_operators_unchanged':True}
 return plan

if __name__=='__main__':
 source=Path(sys.argv[1])
 dest=Path(sys.argv[2])
 panel=sys.argv[3] if len(sys.argv)>3 else source.stem
 plan=update_pdf(source,dest,panel)
 dest.with_suffix('.font_plan.json').write_text(json.dumps(plan,indent=2))
 print(json.dumps({'panel':panel,'blocks':plan['total_text_blocks'],'changed':plan['changed_text_blocks'],'output':str(dest)}))
