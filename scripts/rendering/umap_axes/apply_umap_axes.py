from pathlib import Path
import json
import re
import numpy as np
import pymupdf as fitz
import matplotlib.font_manager as fm


def apply_umap_axes(source, destination, figure, font_path=None):
    source = Path(source)
    destination = Path(destination)
    settings = json.loads(Path(__file__).with_name('axis_layouts.json').read_text())
    if figure not in settings:
        return source
    setting = settings[figure]
    spec = setting
    font_path = Path(font_path or fm.findfont('Arial', fallback_to_default=False))
    fonts = font_path.parent
    font = fitz.Font(fontfile=str(font_path))
    document = fitz.open(source)
    page = document[0]
    if tuple(page.rect) != tuple(setting['page_rect']):
        document.close()
        return source
    relative = Path(setting['panel_pdf'])
    labels = [span for block in page.get_text('dict')['blocks'] for line in block.get('lines', []) for span in line['spans'] if re.fullmatch(r'UMAP\s*[12]', span['text'])]
    x,y = setting['origin'] if 'origin' in setting else setting['axes'][:2]
    length = setting['length'] if 'length' in setting else setting['axes'][2]
    connected = False
    for drawing in page.get_drawings():
        lines = [item for item in drawing['items'] if item[0]=='l']
        points = [list(p) for line in lines for p in line[1:3]]
        targets = [[x,y],[x+length,y],[x,y-length]]
        if all(any(np.allclose(p,t,atol=.002,rtol=0) for p in points) for t in targets):
            connected = True
    if connected and (len(labels)==2 or figure in ['ExtendedData4a','ExtendedData6a']):
        document.close()
        return source

    def add_connected_axes(page,x,y,length,font_size,existing_labels=False,line_width=.7):
        shape=page.new_shape()
        shape.draw_polyline([(x,y-length),(x,y),(x+length,y)])
        shape.finish(width=line_width,color=(0,0,0),lineCap=0,lineJoin=0,closePath=False)
        if not existing_labels:
            tip=length*.09
            shape.draw_polyline([(x-tip*.45,y-length+tip),(x,y-length),(x+tip*.45,y-length+tip)])
            shape.draw_polyline([(x+length-tip,y-tip*.45),(x+length,y),(x+length-tip,y+tip*.45)])
            shape.finish(width=line_width,color=(0,0,0),lineCap=0,lineJoin=0,closePath=False)
        shape.commit()
        if not existing_labels:
            page.insert_font(fontname='HOCAArial',fontfile=str(font_path))
            w=font.text_length('UMAP1',fontsize=font_size)
            page.insert_text((x+(length-w)/2,y+font_size*1.4),'UMAP1',fontname='HOCAArial',fontsize=font_size)
            w=font.text_length('UMAP2',fontsize=font_size)
            page.insert_text((x-font_size*.65,y-(length-w)/2),'UMAP2',fontname='HOCAArial',fontsize=font_size,rotate=90)
    if setting['variant']=='first':
        if setting.get('clear_axes_rect'):
            page.add_redact_annot(fitz.Rect(*setting['clear_axes_rect']),fill=None,cross_out=False)
            page.apply_redactions(images=0,graphics=2,text=0)
        page.insert_font(fontname='HOCAArialUMAP',fontfile=str(font_path))
        x,y=setting['origin']
        length=setting['length']
        size=setting['fontsize']
        line_width=max(.55,length*.022)
        shape=page.new_shape()
        shape.draw_polyline([fitz.Point(x,y-length),fitz.Point(x,y),fitz.Point(x+length,y)])
        shape.finish(color=(0,0,0),width=line_width,lineCap=0,lineJoin=0,closePath=False)
        shape.commit()
        tip=max(1.2,length*.10)
        shape=page.new_shape()
        shape.draw_polyline([fitz.Point(x+length-tip,y-tip*.5),fitz.Point(x+length,y),fitz.Point(x+length-tip,y+tip*.5)])
        shape.finish(color=(0,0,0),width=line_width,closePath=False)
        shape.draw_polyline([fitz.Point(x-tip*.5,y-length+tip),fitz.Point(x,y-length),fitz.Point(x+tip*.5,y-length+tip)])
        shape.finish(color=(0,0,0),width=line_width,closePath=False)
        shape.commit()
        font=fitz.Font(fontfile=str(font_path))
        first_width=font.text_length('UMAP1',fontsize=size)
        second_width=font.text_length('UMAP2',fontsize=size)
        page.insert_text((x+length/2-first_width/2,y+size*1.35),'UMAP1',fontname='HOCAArialUMAP',fontsize=size,color=(0,0,0))
        page.insert_text((x-size*.5,y-length/2+second_width/2),'UMAP2',fontname='HOCAArialUMAP',fontsize=size,color=(0,0,0),rotate=90)
    elif setting['variant']=='second':
        x,y,length,font_size,existing_labels,line_width=setting["axes"]
        add_connected_axes(page,x,y,length,font_size,existing_labels,line_width)
    elif setting['variant']=='third':
        if str(relative)=='Extend Figure 3/ExtendedData3d.pdf':
            old_text=[]
            for block in page.get_text('dict')['blocks']:
                for line in block.get('lines',[]):
                    for span in line['spans']:
                        if 'DejaVu' in span['font']:
                            assert line['dir']==(1.0,0.0)
                            old_text.append(span)
                            page.add_redact_annot(fitz.Rect(span['bbox']),fill=None,cross_out=False)
            page.apply_redactions(images=0,graphics=0,text=0)
            page.insert_font(fontname='HOCAArialLegend',fontfile=str(font_path))
            page.insert_font(fontname='HOCAArialLegendBold',fontfile=fm.findfont(fm.FontProperties(family='Arial', weight='bold'), fallback_to_default=False))
            for span in old_text:
                name='HOCAArialLegendBold'if 'Bold'in span['font']else'HOCAArialLegend'
                page.insert_text(span['origin'],span['text'],fontsize=span['size'],fontname=name,color=(0,0,0))
        origin=fitz.Point(*spec['origin'])
        length=spec['length']
        size=spec['font_size']
        ends=[fitz.Point(origin.x+length,origin.y),fitz.Point(origin.x,origin.y-length)]
        if spec['mode']=='connect_existing':ends=[fitz.Point(*point)for point in spec['ends']]
        shape=page.new_shape()
        shape.draw_polyline([ends[0],origin,ends[1]])
        line_width=.5 if size<=6 else .7 if size<=9 else 1.0
        shape.finish(color=(0,0,0),width=line_width,closePath=False,lineCap=0,lineJoin=0)
        shape.commit()
        if spec['mode']=='add':
            head=max(2,size*.52)
            for endpoint,points in [
                (ends[0],[(ends[0].x-head,ends[0].y-head*.45),(ends[0].x,ends[0].y),(ends[0].x-head,ends[0].y+head*.45)]),
                (ends[1],[(ends[1].x-head*.45,ends[1].y+head),(ends[1].x,ends[1].y),(ends[1].x+head*.45,ends[1].y+head)]),
            ]:
                arrow=page.new_shape()
                arrow.draw_polyline(points)
                arrow.finish(color=(0,0,0),fill=(0,0,0),width=.1,closePath=True)
                arrow.commit()
            page.insert_font(fontname='HOCAArialAxes',fontfile=str(font_path))
            text_width=font.text_length('UMAP1',fontsize=size)
            page.insert_text((origin.x+length/2-text_width/2,origin.y+size*1.8),'UMAP1',fontsize=size,fontname='HOCAArialAxes',color=(0,0,0))
            text_width=font.text_length('UMAP2',fontsize=size)
            page.insert_text((origin.x-size*.4,origin.y-length/2+text_width/2),'UMAP2',fontsize=size,fontname='HOCAArialAxes',color=(0,0,0),rotate=90)
    elif setting['variant']=='fourth':
        old_labels=[]
        for block in page.get_text('dict')['blocks']:
            for line in block.get('lines',[]):
                for span in line['spans']:
                    if re.fullmatch(r'UMAP\s*[12]',span['text']):
                        old_labels.append(span)
                        page.add_redact_annot(fitz.Rect(span['bbox']),fill=None,cross_out=False)
        page.apply_redactions(images=0,graphics=0,text=0)
        origin=fitz.Point(11,505)
        length=24
        size=7
        x_end=fitz.Point(origin.x+length,origin.y)
        y_end=fitz.Point(origin.x,origin.y-length)
        shape=page.new_shape()
        shape.draw_polyline([x_end,origin,y_end])
        shape.finish(color=(0,0,0),width=.65,closePath=False,lineCap=0,lineJoin=0)
        shape.commit()
        head=3.2
        for points in [
         [(x_end.x-head,x_end.y-head*.45),(x_end.x,x_end.y),(x_end.x-head,x_end.y+head*.45)],
         [(y_end.x-head*.45,y_end.y+head),(y_end.x,y_end.y),(y_end.x+head*.45,y_end.y+head)],
        ]:
            arrow=page.new_shape()
            arrow.draw_polyline(points)
            arrow.finish(color=(0,0,0),fill=(0,0,0),width=.1,closePath=True)
            arrow.commit()
        page.insert_font(fontname='HOCAArialAxes',fontfile=str(font_path))
        width=font.text_length('UMAP1',fontsize=size)
        page.insert_text((origin.x+length/2-width/2,origin.y+size*1.8),'UMAP1',fontsize=size,fontname='HOCAArialAxes',color=(0,0,0))
        width=font.text_length('UMAP2',fontsize=size)
        page.insert_text((origin.x-size*.4,origin.y-length/2+width/2),'UMAP2',fontsize=size,fontname='HOCAArialAxes',color=(0,0,0),rotate=90)
    destination.parent.mkdir(parents=True,exist_ok=True)
    temporary = destination.with_name(destination.stem+'_axes_work.pdf')
    save_pdf = getattr(fitz.Document, "_hoca_original_document_save", fitz.Document.save)
    save_pdf(document, temporary,garbage=4,deflate=True)
    document.close()
    temporary.replace(destination)
    return destination
