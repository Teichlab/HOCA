from pathlib import Path
import os
import sys
HOCA_REPO = Path(os.environ.get("HOCA_REPO", Path.cwd())).expanduser().resolve()
HOCA_DATA = Path(os.environ.get("HOCA_DATA", HOCA_REPO / "data")).expanduser().resolve()
HOCA_OUTPUT = Path(os.environ.get("HOCA_OUTPUT", HOCA_REPO / "results")).expanduser().resolve()

from pathlib import Path
import json, sys
import numpy as np
from matplotlib import font_manager
from matplotlib.patches import Rectangle
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize,to_hex
from matplotlib.ticker import MaxNLocator,FuncFormatter
sys.path.insert(0, str(Path(__file__).resolve().parent))
from hoca_dotplot_reference import format_dotplot_reference,scientific_marks,FONT_DIRECTORY

def format_summary(dotplot,blocks,row_colours,gene_colours,counts,colour_title,size_title='Cells (%)',audit_path=None,label_size=14):
    labels=list(dotplot.dot_size_df.index);text={label:row_colours.get(label,'#000000') for label in labels};strips={label:'#909090' for label in labels}
    for owner,genes in blocks.items():
        colours={gene_colours.get(g,'#000000') for g in genes}
        assert len(colours)==1,'A physical block must retain its existing common gene colour'
        text[owner]=next(iter(colours))
    result=format_dotplot_reference(dotplot,blocks,strips,text,counts,label_size=label_size,legend_size=11)
    for axis in dotplot.fig.axes:
        if axis.get_visible() and hasattr(axis,'_colorbar'):
            axis.set_title(colour_title,loc='left',fontsize=11,pad=18)
        if axis.get_visible():
            for t in axis.texts:
                if t.get_text()=='Fraction of cells\nin group (%)':t.set_text(size_title)
    dotplot.fig.canvas.draw();result['publication_colour_title']=colour_title;result['publication_size_title']=size_title
    if audit_path is not None:Path(audit_path).write_text(json.dumps(result,indent=2)+'\n')
    return result

def format_ed3_composite(figure,dotplot,umap_axis,gene_columns,palette,counts,audit_path=None):
    main=dotplot.get_axes()['mainplot_ax'];figure.canvas.draw();before=scientific_marks(main)
    protected=[(np.array(c.get_offsets(),copy=True),np.array(c.get_facecolors(),copy=True),np.array(c.get_sizes(),copy=True)) for c in umap_axis.collections]
    texts_before=[(t.get_text(),t.get_position(),t.get_fontsize(),to_hex(t.get_color())) for t in umap_axis.texts]
    limits_before=[umap_axis.get_xlim(),umap_axis.get_ylim()];old_width,old_height=figure.get_size_inches()*72
    box=umap_axis.get_position();old_umap_box=[box.x0*old_width,box.y0*old_height,box.width*old_width,box.height*old_height]
    captions=[(t,np.array(t.get_position())*[old_width,old_height]) for t in figure.texts]
    for axis in figure.axes:
        if axis not in [main,umap_axis]:axis.set_visible(False)
    width=474.;height=190.;translation=18.
    figure.set_size_inches(width/72,height/72,forward=True)
    umap_axis.set_position([old_umap_box[0]/width,(old_umap_box[1]+translation)/height,old_umap_box[2]/width,old_umap_box[3]/height])
    for t,xy in captions:t.set_position((xy+[0,translation])/[width,height])
    main_left=237.;main_width=190.;main_height=136.8;main_bottom=31.2
    main.set_position([main_left/width,main_bottom/height,main_width/width,main_height/height])
    regular=font_manager.FontProperties(fname=str(FONT_DIRECTORY/'Arial.TTF'));italic=font_manager.FontProperties(fname=str(FONT_DIRECTORY/'Ariali.TTF'),style='italic')
    for tick,gene,colour in zip(main.get_xticklabels(),gene_columns.gene,gene_columns.color):
        tick.set_text(gene);tick.set_fontproperties(italic);tick.set_fontsize(6.5);tick.set_fontstyle('italic');tick.set_rotation(45);tick.set_rotation_mode('anchor');tick.set_ha('right');tick.set_va('top');tick.set_color(colour)
    for tick,label,colour in zip(main.get_yticklabels(),palette.display_label,palette.text_color):
        tick.set_text(label);tick.set_fontproperties(regular);tick.set_fontsize(6.5);tick.set_color(colour)
    main.tick_params(length=0,pad=2)
    for spine in main.spines.values():spine.set_visible(False)
    strip=figure.add_axes([main_left/width,170.0/height,main_width/width,3.5/height]);strip.set_xlim(0,len(gene_columns));strip.set_ylim(0,1);strip.set_axis_off()
    point_palette=palette.set_index('celltype_level4').point_color.to_dict()
    for i,row in gene_columns.iterrows():
        main.add_patch(Rectangle((i+.035,.025),.93,len(palette)-.05,fill=False,edgecolor='black',linewidth=.4))
        strip.add_patch(Rectangle((i+.035,0),.93,1,facecolor=point_palette[row.owner],edgecolor='none'))
    ca=figure.add_axes([435/width,main_bottom/height,26/width,main_height/height]);values=counts.reindex(palette.celltype_level4);assert values.notna().all()
    ca.barh(np.arange(len(palette))+.5,values.to_numpy(),height=.64,color='#B9B9B9',edgecolor='none');ca.set_ylim(len(palette),0);ca.set_yticks([]);ca.xaxis.set_major_locator(MaxNLocator(nbins=2));ca.xaxis.set_major_formatter(FuncFormatter(lambda v,p:f'{v/1000:g}k' if v>=1000 else f'{v:g}'));ca.tick_params(axis='x',length=1.5,width=.4,labelsize=5.5,pad=1);ca.set_xlabel('Count',fontsize=6,labelpad=2)
    for side in ['top','right','left']:ca.spines[side].set_visible(False)
    ca.spines['bottom'].set_linewidth(.4)
    legend=figure.add_axes([237/width,176/height,105/width,11/height]);legend.set_xlim(0,105);legend.set_ylim(0,11);legend.set_axis_off();legend.text(0,7.5,'Cells (%)',fontsize=6,va='center')
    fractions=np.array([.25,.5,1.]);legend.scatter([47,66,86],[7.5]*3,s=40 * (6.5 / 6) ** 2 * fractions,c='#555555',edgecolors='none',clip_on=False)
    for x,f in zip([47,66,86],fractions):legend.text(x,.8,f'{f:.0%}',fontsize=5.5,ha='center',va='bottom')
    cax=figure.add_axes([366/width,180/height,61/width,3.5/height]);bar=figure.colorbar(ScalarMappable(norm=Normalize(0,1),cmap='Reds'),cax=cax,orientation='horizontal',ticks=[0,1]);bar.outline.set_visible(False);cax.tick_params(length=0,labelsize=5.5,pad=1);cax.set_title('Mean expression (gene-scaled)',fontsize=5.5,pad=3)
    for axis in figure.axes:axis.grid(False);axis.patch.set_alpha(0)
    figure.patch.set_alpha(0);figure.canvas.draw();assert scientific_marks(main)==before
    for c,(offsets,colours,sizes) in zip(umap_axis.collections,protected):
        assert np.array_equal(c.get_offsets(),offsets) and np.array_equal(c.get_facecolors(),colours) and np.array_equal(c.get_sizes(),sizes)
    assert texts_before==[(t.get_text(),t.get_position(),t.get_fontsize(),to_hex(t.get_color())) for t in umap_axis.texts];assert limits_before==[umap_axis.get_xlim(),umap_axis.get_ylim()]
    result={'status':'PASS','scientific_marks_unchanged':True,'scientific_marks_sha256':before,'umap_collections_text_positions_fonts_colours_limits_unchanged':True,'umap_physical_size_pt':old_umap_box[2:],'umap_translation_pt':[0,translation],'canvas_pt':[width,height],'gene_fontsize_pt':6.5,'gene_rotation':45,'gene_italic':True,'counts':values.astype(int).to_dict(),'gene_order':gene_columns.gene.tolist(),'expression_cmap':'Reds','expression_limits':[0,1],'size_mapping':'0 for undetected; 0.8 + 15*sqrt(detection) otherwise'}
    if audit_path is not None:Path(audit_path).write_text(json.dumps(result,indent=2)+'\n')
    return result

def frame_response33(figure,axis,genes,counts,colour,audit_path=None):
    figure.canvas.draw();before=scientific_marks(axis);protected=[a for a in figure.axes if a is not axis];protected_state=[(a.get_position().bounds,[np.array(c.get_offsets(),copy=True) for c in a.collections]) for a in protected]
    italic=font_manager.FontProperties(fname=str(FONT_DIRECTORY/'Ariali.TTF'),style='italic')
    for tick in axis.get_xticklabels():tick.set_fontproperties(italic);tick.set_fontsize(20);tick.set_rotation(45);tick.set_rotation_mode('anchor');tick.set_ha('right');tick.set_color('black')
    axis.set_position([.03,.095,.875,.085])
    for start,stop in [(-.5,1.5),(1.5,3.5),(3.5,9.5)]:
        axis.add_patch(Rectangle((start+.035,-.475),stop-start-.07,1.95,fill=False,edgecolor='black',linewidth=.7))
        axis.add_patch(Rectangle((start+.035,1.025),stop-start-.07,.035,transform=axis.get_xaxis_transform(),facecolor='#909090',edgecolor='none',clip_on=False))
    count_axis=figure.add_axes([.918,.095,.065,.085]);count_axis.barh([0,1],counts,height=.6,color='#B9B9B9',edgecolor='none');count_axis.set_ylim(1.65,-.65);count_axis.set_yticks([]);count_axis.xaxis.set_major_locator(MaxNLocator(nbins=2));count_axis.xaxis.set_major_formatter(FuncFormatter(lambda v,p:f'{v/1000:g}k' if v>=1000 else f'{v:g}'));count_axis.tick_params(labelsize=13,length=2,pad=2);count_axis.set_xlabel('Count',fontsize=14,labelpad=3)
    for side in ['top','right','left']:count_axis.spines[side].set_visible(False)
    count_axis.spines['bottom'].set_linewidth(.7)
    for a in figure.axes:a.grid(False);a.patch.set_alpha(0)
    figure.patch.set_alpha(0);figure.canvas.draw();assert scientific_marks(axis)==before
    for a,(bounds,offsets) in zip(protected,protected_state):
        assert a.get_position().bounds==bounds
        for c,old in zip(a.collections,offsets):assert np.array_equal(c.get_offsets(),old)
    result={'status':'PASS','scientific_marks_unchanged':True,'scientific_marks_sha256':before,'non_marker_axes_and_offsets_unchanged':True,'gene_order':genes,'gene_text_colour':'black','top_strip_colour':'#909090','gene_fontsize_pt':20,'gene_rotation':45,'gene_italic':True,'counts':list(map(int,counts)),'expression_cmap':['#F3EFF3',colour],'limits':[0,1],'size_mapping':'800 * raw detection fraction'}
    if audit_path is not None:Path(audit_path).write_text(json.dumps(result,indent=2)+'\n')
    return result
