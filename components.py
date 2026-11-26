import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


class LSKblock(nn.Module):
    def __init__(self, input_dim):
        """
        LSKblock 初始化函数
        Args:
            input_dim (int): 输入通道的数量。
        """
        super().__init__()
        # 第一个卷积层，使用 5x5 的卷积核，通道数与输入一致，采用深度可分离卷积（groups=dim）。
        self.conv0 = nn.Conv2d(input_dim, input_dim, 5, padding=2, groups=input_dim)
        # 第二个卷积层，使用 7x7 的卷积核，采用深度可分离卷积，并设置扩展卷积（dilation=3）和较大的填充（padding=9）来扩大感受野。
        self.conv_spatial = nn.Conv2d(input_dim, input_dim, 7, stride=1, padding=9, groups=input_dim, dilation=3)
        # 第三个卷积层，使用 1x1 的卷积核，将通道数减少一半（dim -> dim//2）。
        self.conv1 = nn.Conv2d(input_dim, input_dim // 2, 1)
        # 第四个卷积层，使用 1x1 的卷积核，将通道数减少一半（dim -> dim//2）。
        self.conv2 = nn.Conv2d(input_dim, input_dim // 2, 1)
        # 用于通道间注意力机制的卷积层，接收 2 个通道的数据并输出 2 个通道，卷积核大小为 7x7。
        self.conv_squeeze = nn.Conv2d(2, 2, 7, padding=3)
        # 最后一个卷积层，使用 1x1 的卷积核，将通道数恢复到原始输入的维度（dim//2 -> dim）。
        self.conv = nn.Conv2d(input_dim // 2, input_dim, 1)

    def forward(self, x):
        """
        前向传播函数
        Args:
            x (Tensor): 输入张量，形状为 (batch_size, channels, height, width)。
        Returns:
            Tensor: 输出张量，形状与输入相同。
        """
        # 通过第一个卷积层，获取局部特征（5x5 卷积）。
        attn1 = self.conv0(x)
        # 通过第二个卷积层，获取更大范围的空间特征（7x7 扩展卷积）。
        attn2 = self.conv_spatial(attn1)
        # 通过第三个卷积层，减少通道数（1x1 卷积，dim -> dim//2）。
        attn1 = self.conv1(attn1)
        # 通过第四个卷积层，减少通道数（1x1 卷积，dim -> dim//2）。
        attn2 = self.conv2(attn2)
        # 将两个不同感受野的特征在通道维度上进行拼接，形成一个新的张量。
        attn = torch.cat([attn1, attn2], dim=1)
        # 对拼接后的特征图计算通道维度的平均值特征（avg_attn）。
        avg_attn = torch.mean(attn, dim=1, keepdim=True)
        # 对拼接后的特征图计算通道维度的最大值特征（max_attn）。
        max_attn, _ = torch.max(attn, dim=1, keepdim=True)
        # 将平均值特征和最大值特征在通道维度上进行拼接。
        agg = torch.cat([avg_attn, max_attn], dim=1)
        # 通过注意力机制卷积层，生成两个通道的注意力权重。
        sig = self.conv_squeeze(agg).sigmoid()
        # 将两个不同感受野的特征分别乘以相应的注意力权重。
        attn = attn1 * sig[:, 0, :, :].unsqueeze(1) + attn2 * sig[:, 1, :, :].unsqueeze(1)
        # 通过最后一个卷积层，将通道数恢复到原始输入的维度。
        attn = self.conv(attn)
        # 将原始输入与注意力加权后的特征相乘，得到增强后的输出。
        return x * attn


class HaarDWT(nn.Module):
    """使用步长为1的Haar滤波器提取原尺寸低频和三个高频子带。"""

    def __init__(self, padding_mode="replicate"):
        super().__init__()
        self.padding_mode = padding_mode

        low = torch.tensor([[1.0, 1.0], [1.0, 1.0]]) / 2
        lh = torch.tensor([[-1.0, -1.0], [1.0, 1.0]]) / 2
        hl = torch.tensor([[-1.0, 1.0], [-1.0, 1.0]]) / 2
        hh = torch.tensor([[1.0, -1.0], [-1.0, 1.0]]) / 2

        self.register_buffer("filters", torch.stack([low, lh, hl, hh], dim=0).unsqueeze(1))

    def forward(self, x):
        """返回LL和LH、HL、HH"""
        batch, channels, height, width = x.shape
        filters = self.filters.to(device=x.device, dtype=x.dtype).repeat(channels, 1, 1, 1)

        padded = F.pad(x, (0, 1, 0, 1), mode=self.padding_mode)

        bands = F.conv2d(padded, filters, stride=1, padding=0, groups=channels)
        bands = bands.reshape(batch, channels, 4, height, width)

        low_frequency = bands[:, :, 0]  # [B, C, H, W]
        high_frequency = bands[:, :, 1:].reshape(  # [B, C*3, H, W]
            batch, channels * 3, height, width
        )
        return high_frequency, low_frequency


class WindowAttentionBase(nn.Module):
    """窗口注意力基类：提供通用的窗口注意力计算"""

    def __init__(self, dim, window_size=8):
        super().__init__()
        self.window_size = window_size
        self.scale = dim ** -0.5

    def window_attention(self, q, k, v):
        B, C, H, W = q.shape
        ws = self.window_size

        pad_h = (ws - H % ws) % ws
        pad_w = (ws - W % ws) % ws
        if pad_h > 0 or pad_w > 0:
            q = nn.functional.pad(q, (0, pad_w, 0, pad_h))
            k = nn.functional.pad(k, (0, pad_w, 0, pad_h))
            v = nn.functional.pad(v, (0, pad_w, 0, pad_h))

        Hp, Wp = q.shape[2], q.shape[3]

        q_win = q.reshape(B, C, Hp // ws, ws, Wp // ws, ws).permute(2, 4, 0, 1, 3, 5)
        k_win = k.reshape(B, C, Hp // ws, ws, Wp // ws, ws).permute(2, 4, 0, 1, 3, 5)
        v_win = v.reshape(B, C, Hp // ws, ws, Wp // ws, ws).permute(2, 4, 0, 1, 3, 5)

        num_h_windows, num_w_windows = Hp // ws, Wp // ws
        num_windows = num_h_windows * num_w_windows
        q_win = q_win.reshape(num_windows * B, C, ws * ws)
        k_win = k_win.reshape(num_windows * B, C, ws * ws)
        v_win = v_win.reshape(num_windows * B, C, ws * ws)

        attn = torch.softmax((q_win.transpose(-2, -1) @ k_win) * self.scale, dim=-1)

        out_win = (v_win @ attn.transpose(-2, -1)).reshape(num_windows, B, C, ws, ws)
        out_win = out_win.permute(1, 2, 0, 3, 4).reshape(B, C, num_h_windows, num_w_windows, ws, ws)
        out = out_win.permute(0, 1, 2, 4, 3, 5).reshape(B, C, Hp, Wp)

        # 裁剪回原始尺寸
        return out[:, :, :H, :W]


class SelectiveStateScan(nn.Module):
    """对[B,L,C]序列执行输入相关的选择性状态递推。"""

    def __init__(self, dim, state_dim=16, chunk_size=32):
        super().__init__()
        self.state_dim = state_dim
        self.chunk_size = chunk_size
        self.parameter_projection = nn.Linear(dim, state_dim * 3, bias=True)
        self.output_projection = nn.Linear(state_dim, dim, bias=True)
        self.output_norm = nn.LayerNorm(dim)  # 新增：稳定输出尺度
        self.skip = nn.Parameter(torch.ones(dim))
        self.decay = nn.Parameter(torch.arange(1, state_dim + 1).float().log())

    @staticmethod
    def _scan_chunk(state, transition_chunk, state_input_chunk, output_gate_chunk):
        """对一个时间块执行 SSM 递推，供梯度检查点包裹（纯张量输入/输出）。"""
        chunk_len = transition_chunk.shape[1]
        outputs = []
        for t in range(chunk_len):
            state = torch.addcmul(state_input_chunk[:, t], transition_chunk[:, t], state)
            outputs.append(output_gate_chunk[:, t] * state)
        return state, torch.stack(outputs, dim=1)

    def forward(self, sequence):
        """输入[B,L,C]序列并返回相同形状的扫描结果。"""
        parameters = self.parameter_projection(sequence)
        delta, input_gate, output_gate = parameters.chunk(3, dim=-1)
        delta = F.softplus(delta)
        input_gate = torch.sigmoid(input_gate)
        output_gate = torch.sigmoid(output_gate)

        decay = -torch.exp(self.decay).view(1, 1, -1)
        transition = torch.exp(delta * decay).clamp(1e-4, 1.0)
        state_input = input_gate * sequence.mean(dim=-1, keepdim=True)

        seq_len = sequence.shape[1]
        state = sequence.new_zeros(sequence.shape[0], self.state_dim)

        # 训练时对递推循环分块做梯度检查点：只保留每块边界状态，块内中间状态反向重算
        use_ckpt = self.training and sequence.requires_grad and self.chunk_size < seq_len
        if use_ckpt:
            out_chunks = []
            for start in range(0, seq_len, self.chunk_size):
                end = min(start + self.chunk_size, seq_len)
                state, out_chunk = checkpoint(
                    self._scan_chunk, state,
                    transition[:, start:end],
                    state_input[:, start:end],
                    output_gate[:, start:end],
                    use_reentrant=False,
                )
                out_chunks.append(out_chunk)
            state_sequence = torch.cat(out_chunks, dim=1)
        else:
            outputs = []
            for index in range(seq_len):
                state = torch.addcmul(state_input[:, index], transition[:, index], state)
                outputs.append(output_gate[:, index] * state)
            state_sequence = torch.stack(outputs, dim=1)

        # 使用 LayerNorm 稳定 SSM 的输出，防止 state 累积导致的特征值爆炸
        return self.output_norm(self.output_projection(state_sequence)) + sequence * self.skip


class FSSQ(nn.Module):
    def __init__(self, input_dim, query_dim=None, hidden_dim=None, state_dim=16):
        super().__init__()
        query_dim = query_dim or input_dim
        hidden_dim = hidden_dim or input_dim

        self.mixing = nn.Sequential(
            nn.Conv2d(input_dim, hidden_dim, 1, bias=True),
            nn.GELU(),
            nn.Conv2d(hidden_dim, hidden_dim, 3, padding=1, groups=hidden_dim, bias=True),
            nn.GELU(),
        )
        self.horizontal_ssm = SelectiveStateScan(hidden_dim, state_dim)
        self.vertical_ssm = SelectiveStateScan(hidden_dim, state_dim)
        self.unmixing = nn.Sequential(
            nn.Conv2d(hidden_dim * 4, hidden_dim, 1, bias=True),
            nn.GELU(),
            nn.Conv2d(hidden_dim, query_dim, 1, bias=True),
        )

        self.query_norm = nn.LayerNorm(query_dim)


    def _horizontal(self, feature):
        """将二维特征按行展开并完成水平双向扫描。"""
        batch, channels, height, width = feature.shape
        sequence = feature.permute(0, 2, 3, 1).reshape(batch * height, width, channels)
        forward = self.horizontal_ssm(sequence)
        backward = torch.flip(
            self.horizontal_ssm(torch.flip(sequence, dims=[1])),
            dims=[1],
        )
        forward = forward.reshape(batch, height, width, channels).permute(0, 3, 1, 2)
        backward = backward.reshape(batch, height, width, channels).permute(0, 3, 1, 2)
        return forward, backward

    def _vertical(self, feature):
        """将二维特征按列展开并完成垂直双向扫描。"""
        batch, channels, height, width = feature.shape
        sequence = feature.permute(0, 3, 2, 1).reshape(batch * width, height, channels)
        forward = self.vertical_ssm(sequence)
        backward = torch.flip(
            self.vertical_ssm(torch.flip(sequence, dims=[1])),
            dims=[1],
        )
        forward = forward.reshape(batch, width, height, channels).permute(0, 3, 2, 1)
        backward = backward.reshape(batch, width, height, channels).permute(0, 3, 2, 1)
        return forward, backward

    def forward(self, feature):
        mixed = self.mixing(feature)
        left, right = self._horizontal(mixed)
        top, bottom = self._vertical(mixed)
        query = self.unmixing(torch.cat([left, right, top, bottom], dim=1))
        return query


class FreqCrossRepresentationInteraction(WindowAttentionBase):
    def __init__(self, input_dim, window_size=8):
        super().__init__(input_dim, window_size)
        self.q_fwd = nn.Conv2d(input_dim, input_dim, 1, bias=False)
        self.k_fwd = nn.Conv2d(input_dim, input_dim, 1, bias=False)
        self.v_fwd = FSSQ(input_dim, query_dim=input_dim, hidden_dim=input_dim, state_dim=input_dim // 2)

        self.q_bwd = nn.Conv2d(input_dim, input_dim, 1, bias=False)
        self.k_bwd = nn.Conv2d(input_dim, input_dim, 1, bias=False)
        self.v_bwd = FSSQ(input_dim, query_dim=input_dim, hidden_dim=input_dim, state_dim=input_dim // 2)

    def forward(self, x, y):
        x_q = self.q_fwd(x)
        x_k = self.k_fwd(x)
        x_v = self.v_fwd(x)

        y_q = self.q_bwd(y)
        y_k = self.k_bwd(y)
        y_v = self.v_bwd(y)

        fwd = self.window_attention(x_q, y_k, y_v)

        bwd = self.window_attention(y_q, x_k, x_v)

        return x + fwd, y + bwd
