"""
该文件主要定义了一个BaseDataset()类
BaseDataset()类里面的函数主要作用有
+ 加载数据
+ 缩放数据
+ 数据格式变换
+ 数据的长度
+ 将数据转化成一个个的batch
+ 返回指定索引的数据
"""
from torch.utils.data import Dataset, DataLoader#从torch.utils.data模块导入Dataset, DataLoader这俩类
from torch import FloatTensor#torch 库中导入 FloatTensor 类。FloatTensor 类是 torch 库中用来表示浮点数张量（tensor）的数据类型
import dgl#导入 DGL库
#DGL 是一个用于图神经网络的开源库，提供了丰富的图神经网络模型和工具，方便用户进行图数据的建模和分析。
from dgl.data.utils import load_graphs#DGL（Deep Graph Library）库的 data.utils 模块中导入 load_graphs 函数。load_graphs 函数通常用于加载图数据集
from datasets import util#从datasets的库中导入 util 模块
from tqdm import tqdm#从tqdm 库中导入tqdm模块
from abc import abstractmethod
#abc模块中导入abstractmethod装饰器。abstractmethod 装饰器用于声明一个抽象方法，该方法在子类中必须被实现，否则会导致子类无法实例化。通过使用 abstractmethod 装饰器，可以定义抽象基类（Abstract Base Class）和规范子类需要实现的方法。

class BaseDataset(Dataset):
    #定义了一个BaseDataset类该类继承了Dataset类
    @staticmethod
    #修饰类方法，静态方法。不传入代表实例对象的self参数，并且不强制要求传递任何参数，可以被类直接调用。静态方法是独立于类的一个单独函数，只是寄存在一个类名下。
    #静态方法就是类对外部函数的封装，有助于优化代码结构和提高程序的可读性。
    #简言之静态方法就是一个独立的函数只不过在类内罢了
    @abstractmethod
    #抽象方法。用于程序接口的控制。含有abstractmethod 方法的类不能实例化，继承了含abstractmethod方法的子类必须复写所有abstractmethod装饰的方法，未被装饰的不重写。
    #简言之有这个方法的类不能实例化，其子类必须重写该函数
    def num_classes():
        pass

    def load_graphs(self, file_paths, center_and_scale=True):
        #file_paths: 这是一个文件路径列表，即包含多个文件路径
        #center_and_scale表示是否需要对数据进行居中和缩放处理
        self.data = []
        for fn in tqdm(file_paths):#弄一个进度条
            if not fn.exists():#如果文件不存在，则会跳过当前文件的处理，继续处理下一个文件
                continue
            sample = self.load_one_graph(fn)#加载一个图
            if sample is None:
                continue
            if sample["graph"].edata["x"].size(0) == 0:
                # Catch the case of graphs with no edges
                continue
            self.data.append(sample)#放到数据列表里
        if center_and_scale:
            self.center_and_scale()
        self.convert_to_float32()
    
    def load_one_graph(self, file_path):#这里加载的实际上就是.bin文件
        #该函数的作用是加载一张图
        #输入:一个文件路径
        #输出:该路径的第一个图和名称
        graph = load_graphs(str(file_path))[0][0]
        sample = {"graph": graph, "filename": file_path.stem}
        #用于获取路径的基本名称（不包含扩展名），可以理解为这里加载了一张图和其对应的标签
        return sample

    def center_and_scale(self):#对加载的图数据进行居中和缩放处理，确保数据合理范围内
        for i in range(len(self.data)):
            self.data[i]["graph"].ndata["x"], center, scale = util.center_and_scale_uvgrid(
                self.data[i]["graph"].ndata["x"], return_center_scale=True
            )
            self.data[i]["graph"].edata["x"][..., :3] -= center
            self.data[i]["graph"].edata["x"][..., :3] *= scale

    def convert_to_float32(self):#将加载的图数据转换为FloatTensor类型。
        for i in range(len(self.data)):
            self.data[i]["graph"].ndata["x"] = self.data[i]["graph"].ndata["x"].type(FloatTensor)
            self.data[i]["graph"].edata["x"] = self.data[i]["graph"].edata["x"].type(FloatTensor)

    def __len__(self):#返回self.data的长度
        return len(self.data)

    def __getitem__(self, idx):#返回指定索引处的图数据样本。
        sample = self.data[idx]
        if self.random_rotate:
            rotation = util.get_random_rotation()
            sample["graph"].ndata["x"] = util.rotate_uvgrid(sample["graph"].ndata["x"], rotation)
            sample["graph"].edata["x"] = util.rotate_uvgrid(sample["graph"].edata["x"], rotation)
        return sample

    def _collate(self, batch):#_collate：将多个图数据样本合并为一个批次，并返回该批次的图数据和文件名
        batched_graph = dgl.batch([sample["graph"] for sample in batch])
        batched_filenames = [sample["filename"] for sample in batch]
        return {"graph": batched_graph, "filename": batched_filenames}

    def get_dataloader(self, batch_size=128, shuffle=True, num_workers=0):#返回一个数据生成器，该生成器可以迭代地生成数据批次，以便进行训练或测试。
        return DataLoader(
            self,
            batch_size=batch_size,
            shuffle=shuffle,
            collate_fn=self._collate,
            num_workers=num_workers,  # Can be set to non-zero on Linux
            drop_last=False,
        )
