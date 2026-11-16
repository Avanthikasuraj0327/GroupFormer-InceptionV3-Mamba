from .st_plus_tr_cross_cluster import ST_plus_TR_cross_cluster
from .global_sttr import global_sttr

model_zoo = {
    'global_sttr': global_sttr,
    'st_plus_tr_cross_cluster': ST_plus_TR_cross_cluster,
}

try:
    from .st_plus_tr_cross_cluster_mamba import (
        ST_plus_TR_cross_cluster as ST_plus_TR_cross_cluster_mamba
    )
    model_zoo['st_plus_tr_cross_cluster_mamba'] = ST_plus_TR_cross_cluster_mamba
except ImportError:
    pass


def HeadBuilder(config):
    model = model_zoo[config.type.lower()](config)
    return model
