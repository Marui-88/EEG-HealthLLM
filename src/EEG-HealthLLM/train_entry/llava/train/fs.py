"""
,  OSS 
"""
import json
import os
from pathlib import Path
import torch


def read_json(path: str):
    """
     JSON ( OSS )
    
    Args:
        path: ( OSS ,  oss://bucket/path/file.json)
    
    Returns:
        JSON ()
    """
    #  OSS , 
    if path.startswith('oss://'):
        #  OSS 
        # ,  OSS , 
        raise NotImplementedError("OSS , ")
    
    # 
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def read(path: str, mode: str = 'rb'):
    """
    ( OSS )
    
    Args:
        path: ( OSS )
        mode: ( 'rb')
    
    Returns:
        ( Image.open )
    """
    #  OSS , 
    if path.startswith('oss://'):
        #  OSS 
        raise NotImplementedError("OSS , ")
    
    # 
    # ( Image.open)
    return open(path, mode)


def load(path: str, map_location=None):
    """
    EnglishweightsEnglish().
    """
    if path.startswith('oss://'):
        raise NotImplementedError("OSS , ")
    return torch.load(path, map_location=map_location)

