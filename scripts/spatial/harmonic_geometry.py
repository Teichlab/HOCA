import numpy as np
from scipy import ndimage, sparse
from scipy.sparse.linalg import spsolve
from matplotlib.path import Path as MplPath

def polygon_membership(geometry, points, scale=1.0, origin=(0.0,0.0), divisor=1.0):
    polygons=[geometry['coordinates']] if geometry['type']=='Polygon' else geometry['coordinates']
    included=np.zeros(len(points),dtype=bool)
    for polygon in polygons:
        ring=(np.asarray(polygon[0],dtype=float)*scale-origin)/divisor
        member=MplPath(ring).contains_points(points)
        for hole in polygon[1:]:
            inner=(np.asarray(hole,dtype=float)*scale-origin)/divisor
            member &= ~MplPath(inner).contains_points(points)
        included |= member
    return included

def harmonic_coordinates(coordinates, geometry, roi_name, surface_name, bm_name, ct_name,
    microns_per_pixel, hires_scale, grid_um, coverage_um, padding_hires_px,
    surface_band_um, bm_band_um, ct_band_um, fallback_bands_um,
    surface_value, bm_value, ct_value):
    x_hires=coordinates['x_fullres'].to_numpy()*hires_scale
    y_hires=coordinates['y_fullres'].to_numpy()*hires_scale
    all_points=[]
    for item in geometry.values():
        polygons=[item['coordinates']] if item['type']=='Polygon' else item['coordinates']
        for polygon in polygons:
            for ring in polygon:
                all_points.extend(ring)
    all_points=np.asarray(all_points,dtype=float)*hires_scale
    x0=max(0,int(np.floor(min(x_hires.min(),all_points[:,0].min())))-padding_hires_px)
    y0=max(0,int(np.floor(min(y_hires.min(),all_points[:,1].min())))-padding_hires_px)
    x1=int(np.ceil(max(x_hires.max(),all_points[:,0].max())))+padding_hires_px
    y1=int(np.ceil(max(y_hires.max(),all_points[:,1].max())))+padding_hires_px
    grid_px=grid_um/(microns_per_pixel/hires_scale)
    shape=(int(np.ceil((y1-y0)/grid_px)),int(np.ceil((x1-x0)/grid_px)))
    yy,xx=np.mgrid[0:shape[0],0:shape[1]]
    centres=np.column_stack([xx.ravel()+0.5,yy.ravel()+0.5])
    raw={}
    for name,item in geometry.items():
        raw[name]=polygon_membership(item,centres,hires_scale,(x0,y0),grid_px).reshape(shape)
        assert raw[name].any(),name
    cell_x=np.rint((x_hires-x0)/grid_px).astype(int)
    cell_y=np.rint((y_hires-y0)/grid_px).astype(int)
    assert ((cell_x>=0)&(cell_x<shape[1])&(cell_y>=0)&(cell_y<shape[0])).all()
    seeds=np.zeros(shape,bool)
    seeds[cell_y,cell_x]=True
    observed=ndimage.distance_transform_edt(~seeds)<=(coverage_um/grid_um)
    domain0=raw[roi_name]&observed
    bands={}
    band_rows=[]
    for name,initial in [(surface_name,surface_band_um),(bm_name,bm_band_um),(ct_name,ct_band_um)]:
        distance=ndimage.distance_transform_edt(~raw[name])
        for width in [initial]+list(fallback_bands_um):
            if width<initial:
                continue
            band=(distance<=max(1,width/grid_um))&domain0
            if band.any():
                bands[name]=band
                band_rows.append(dict(landmark=name,initial_band_um=initial,used_band_um=width))
                break
        assert name in bands
    labels,n_components=ndimage.label(domain0)
    domain=np.zeros(shape,bool)
    component_rows=[]
    for component in range(1,n_components+1):
        member=labels==component
        has_surface=bool((member&bands[surface_name]).any())
        has_bm=bool((member&bands[bm_name]).any())
        has_ct=bool((member&bands[ct_name]).any())
        keep=has_bm and (int(has_surface)+int(has_bm)+int(has_ct)>=2)
        if keep:
            domain |= member
        component_rows.append(dict(component=component,grid_nodes=int(member.sum()),has_surface=has_surface,
            has_BM=has_bm,has_CT=has_ct,retained=keep))
    assert domain.any()
    for name in bands:
        bands[name] &= domain
    fixed=np.zeros(shape,bool)
    values=np.full(shape,np.nan)
    for name,value in [(surface_name,surface_value),(ct_name,ct_value),(bm_name,bm_value)]:
        fixed |= bands[name]
        values[bands[name]]=value
    unknown=domain&~fixed
    index=np.full(shape,-1,dtype=np.int64)
    index[unknown]=np.arange(int(unknown.sum()))
    rows=[]
    columns=[]
    entries=[]
    rhs=np.zeros(int(unknown.sum()))
    for y,x in zip(*np.where(unknown)):
        i=int(index[y,x])
        degree=0
        for dy,dx in [(-1,0),(1,0),(0,-1),(0,1)]:
            ny=y+dy
            nx=x+dx
            if ny<0 or ny>=shape[0] or nx<0 or nx>=shape[1] or not domain[ny,nx]:
                continue
            degree+=1
            if unknown[ny,nx]:
                rows.append(i)
                columns.append(int(index[ny,nx]))
                entries.append(-1.0)
            elif fixed[ny,nx]:
                rhs[i]+=values[ny,nx]
        rows.append(i)
        columns.append(i)
        entries.append(float(degree))
    matrix=sparse.csr_matrix((entries,(rows,columns)),shape=(len(rhs),len(rhs)))
    solution=spsolve(matrix,rhs)
    assert np.isfinite(solution).all()
    residual=float(np.max(np.abs(matrix@solution-rhs)))
    assert residual<1e-10
    score_raw=np.full(shape,np.nan)
    score_raw[fixed]=values[fixed]
    score_raw[unknown]=solution
    assert np.nanmin(score_raw)>=-1-1e-10 and np.nanmax(score_raw)<=1+1e-10
    score=np.clip(score_raw,-1,1)
    exact=polygon_membership(geometry[roi_name],coordinates[['x_fullres','y_fullres']].to_numpy())
    assigned=exact&domain[cell_y,cell_x]
    unit_score=np.where(assigned,score[cell_y,cell_x],np.nan)
    arrays=dict(domain0=domain0,domain=domain,observed=observed,dirichlet=fixed,unknown=unknown,
        boundary=values,score_raw=score_raw,score=score,rhs=rhs,cell_x=cell_x,cell_y=cell_y,
        surface_raw=raw[surface_name],bm_raw=raw[bm_name],ct_raw=raw[ct_name],
        surface_band=bands[surface_name],bm_band=bands[bm_name],ct_band=bands[ct_name])
    details=dict(crop_hires_px=[x0,y0,x1,y1],grid_shape=list(shape),grid_spacing_hires_px=grid_px,
        microns_per_pixel=microns_per_pixel,hires_scale=hires_scale,domain_nodes=int(domain.sum()),
        unknown_nodes=int(unknown.sum()),harmonic_residual_max=residual,band_rows=band_rows,
        component_rows=component_rows)
    return unit_score,assigned,exact,arrays,matrix,details

