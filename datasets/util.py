"""
该文件主要定义了一些用到的函数，将其放在一个文件里作为一个工具包来使用。
"""
import random
import numpy as np
import torch
from scipy.spatial.transform import Rotation
#Rotation是一个用于表示和操作旋转的类。它提供了许多用于创建、组合和应用旋转的方法。


def bounding_box_uvgrid(inp: torch.Tensor):
    pts = inp[..., :3].reshape((-1, 3))#获得这个二维张量的前3列，并且将其重新形状为(-1, 3)的二维数组，其中-1表示自动计算该维度的大小。
    mask = inp[..., 6].reshape(-1)
    #因为下标是从0开始的，故6实际上指的就是第7列。所以这句就是获得第7列的数据，也就是掩码，并且将其重新形状为一维数组。
    point_indices_inside_faces = mask == 1#mask==1 会检查mask数组中的每个位置是不是1
    pts = pts[point_indices_inside_faces, :]#取出掩码为1的那些向量
    return bounding_box_pointcloud(pts)


def bounding_box_pointcloud(pts: torch.Tensor):#计算给定点云的边界框
    x = pts[:, 0]
    y = pts[:, 1]
    z = pts[:, 2]
    box = [[x.min(), y.min(), z.min()], [x.max(), y.max(), z.max()]]
    #取前3列取每一列的最小值和最大值。
    return torch.tensor(box)


def center_and_scale_uvgrid(inp: torch.Tensor, return_center_scale=False):
    bbox = bounding_box_uvgrid(inp)#bbox是(2,3)大小的
    diag = bbox[1] - bbox[0]#计算边界框的对角线长度 diag，并计算缩放比例 scale，使得经过缩放后的 uv 网格能够被包含在一个以原点为中心、边长为 2 的立方体内。
    scale = 2.0 / max(diag[0], diag[1], diag[2])
    center = 0.5 * (bbox[0] + bbox[1])#求出中心点
    inp[..., :3] -= center#计算 uv 网格的中心点 center，并将 uv 网格中的点坐标减去中心点、乘以缩放比例的操作，实现中心化和缩放。
    inp[..., :3] *= scale
    if return_center_scale:
        return inp, center, scale
    return inp


def get_random_rotation():#生成一个随机旋转的函数
    """Get a random rotation in 90 degree increments along the canonical axes"""
    axes = [
        np.array([1, 0, 0]),
        np.array([0, 1, 0]),
        np.array([0, 0, 1]),
    ]#定义了三个轴向量 axes，分别对应于三个坐标轴的单位向量
    angles = [0.0, 90.0, 180.0, 270.0]
    axis = random.choice(axes)#从axes随机选一个(这里因为是二维的故就是随机选一行)，
    angle_radians = np.radians(random.choice(angles))#选择一个角度，并将角度值转换为弧度
    return Rotation.from_rotvec(angle_radians * axis)#函数创建一个旋转矩阵，并将其作为结果返回。


def rotate_uvgrid(inp, rotation):#它接受一个输入张量 inp 和一个旋转矩阵 rotation，然后将图中的节点特征按给定的旋转进行旋转。
    """Rotate the node features in the graph by a given rotation"""
    Rmat = torch.tensor(rotation.as_matrix()).float()
    orig_size = inp[..., :3].size()
    inp[..., :3] = torch.mm(inp[..., :3].view(-1, 3), Rmat).view(
        orig_size
    )  # Points
    inp[..., 3:6] = torch.mm(inp[..., 3:6].view(-1, 3), Rmat).view(
        orig_size
    )  # Normals/tangents
    return inp

#无效的字体列表
INVALID_FONTS = [
    "Bokor",
    "Lao Muang Khong",
    "Lao Sans Pro",
    "MS Outlook",
    "Catamaran Black",
    "Dubai",
    "HoloLens MDL2 Assets",
    "Lao Muang Don",
    "Oxanium Medium",
    "Rounded Mplus 1c",
    "Moul Pali",
    "Noto Sans Tamil",
    "Webdings",
    "Armata",
    "Koulen",
    "Yinmar",
    "Ponnala",
    "Noto Sans Tamil",
    "Chenla",
    "Lohit Devanagari",
    "Metal",
    "MS Office Symbol",
    "Cormorant Garamond Medium",
    "Chiller",
    "Give You Glory",
    "Hind Vadodara Light",
    "Libre Barcode 39 Extended",
    "Myanmar Sans Pro",
    "Scheherazade",
    "Segoe MDL2 Assets",
    "Siemreap",
    "Signika SemiBold" "Taprom",
    "Times New Roman TUR",
    "Playfair Display SC Black",
    "Poppins Thin",
    "Raleway Dots",
    "Raleway Thin",
    "Segoe MDL2 Assets",
    "Segoe MDL2 Assets",
    "Spectral SC ExtraLight",
    "Txt",
    "Uchen",
    "Yinmar",
    "Almarai ExtraBold",
    "Fasthand",
    "Exo",
    "Freckle Face",
    "Montserrat Light",
    "Inter",
    "MS Reference Specialty",
    "MS Outlook",
    "Preah Vihear",
    "Sitara",
    "Barkerville Old Face",
    "Bodoni MT" "Bokor",
    "Fasthand",
    "HoloLens MDL2 Assests",
    "Libre Barcode 39",
    "Lohit Tamil",
    "Marlett",
    "MS outlook",
    "MS office Symbol Semilight",
    "MS office symbol regular",
    "Ms office symbol extralight",
    "Ms Reference speciality",
    "Segoe MDL2 Assets",
    "Siemreap",
    "Sitara",
    "Symbol",
    "Wingdings",
    "Metal",
    "Ponnala",
    "Webdings",
    "Souliyo Unicode",
    "Aguafina Script",
    "Yantramanav Black",
    # "Yaldevi",
    # Taprom,
    # "Zhi Mang Xing",
    # "Taviraj",
    # "SeoulNamsan EB",
]


def valid_font(filename):
    for name in INVALID_FONTS:
        if name.lower() in str(filename).lower():
            return False
    return True
