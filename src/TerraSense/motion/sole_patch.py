"""Intersection of an oriented shoe sole and a stair tread in world coordinates."""
import numpy as np



def get_sole_outline(corners):
    base=corners[corners[:,2] < corners[:,2].min()+1e-7]
    center=base.mean(axis=0)
    return base[np.argsort(np.arctan2(base[:,1]-center[1],base[:,0]-center[0]))]


def clip_tread(outline, surface):
    """Clip a convex world-space outline in its original cyclic order."""
    polygon=outline
    bounds=((0,1,surface.shape.start_x_m),(0,-1,surface.shape.end_x_m),
            (1,1,surface.center_y_m-surface.segment.width_m/2),
            (1,-1,surface.center_y_m+surface.segment.width_m/2))
    for axis,sign,edge in bounds:
        if not len(polygon):
            break
        distance=(polygon[:,axis]-edge)*sign
        if distance.min()>=-1e-12:
            continue
        result=[]
        for i,b in enumerate(polygon):
            a=polygon[i-1]
            da,db=distance[i-1],distance[i]
            if (da>=0)!=(db>=0):
                result.append(a+(b-a)*da/(da-db))
            if db>=0:
                result.append(b)
        polygon=np.asarray(result).reshape(-1,3)
    return polygon
