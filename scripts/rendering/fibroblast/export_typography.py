from pathlib import Path
import os
import sys
HOCA_REPO = Path(os.environ.get("HOCA_REPO", Path.cwd())).expanduser().resolve()
HOCA_DATA = Path(os.environ.get("HOCA_DATA", HOCA_REPO / "data")).expanduser().resolve()
HOCA_OUTPUT = Path(os.environ.get("HOCA_OUTPUT", HOCA_REPO / "results")).expanduser().resolve()

from pathlib import Path
import sys,json,os,hashlib,shutil,io
from PIL import Image
from pdf_text_update import update_pdf,N,fitz
Image.MAX_IMAGE_PIXELS=None

def render_formats(pdf,png_size=None):
 pdf=Path(pdf);png=pdf.with_suffix('.png');svg=pdf.with_suffix('.svg')
 with fitz.open(pdf) as doc:
  page=doc[0]
  if png_size is None:
   if png.exists():
    with Image.open(png) as old:png_size=old.size
   else:png_size=[round(page.rect.width*600/72),round(page.rect.height*600/72)]
  width,height=png_size
  pix=page.get_pixmap(matrix=fitz.Matrix(width/page.rect.width,height/page.rect.height),alpha=True)
  image=Image.open(io.BytesIO(pix.tobytes('png'))).convert('RGBA').crop((0,0,width,height))
  image.save(png,dpi=(600,600))
  if svg.exists():svg.write_text(page.get_svg_image(text_as_path=True))

def format_export(path,panel='',target_size=5.5):
 path=Path(path)
 with fitz.open(path) as doc:
  sizes=[s['size'] for p in doc for b in p.get_text('dict',flags=fitz.TEXTFLAGS_DICT & ~fitz.TEXT_PRESERVE_IMAGES)['blocks'] for l in b.get('lines',[]) for s in l['spans']]
 if not sizes or min(sizes)>=target_size-0.0001:return {'changed':False}
 png=path.with_suffix('.png');size=None
 if png.exists():
  with Image.open(png) as old:size=old.size
 temp=path.with_name('.'+path.stem+'_typography.pdf')
 plan=update_pdf(path,temp,panel,target_size)
 if plan['changed_text_blocks']:
  os.replace(temp,path);render_formats(path,size)
 else:temp.unlink(missing_ok=True)
 return {'changed':bool(plan['changed_text_blocks']),'text_blocks':plan['changed_text_blocks']}
if __name__=='__main__':
 print(json.dumps(format_export(sys.argv[1],sys.argv[2] if len(sys.argv)>2 else '',float(sys.argv[3]) if len(sys.argv)>3 else 5.5)))
