import datetime
import json
import math
import numpy as np
from pathlib import Path
import torch
from torch import nn, backends
from torch.nn import Module, Parameter
import torch.nn.functional as F
import torch.sparse
from numba import jit
from tqdm import tqdm

def trans_to_cuda(variable):
    if torch.cuda.is_available():
        return variable.cuda()
    else:
        return variable

def trans_to_cpu(variable):
    if torch.cuda.is_available():
        return variable.cpu()
    else:
        return variable


class ItemConv(Module):
    def __init__(self, layers, K1, K2, K3, dropout, alpha, emb_size=100):
        super(ItemConv, self).__init__()
        self.emb_size = emb_size
        self.layers = layers
        self.w_item = nn.ModuleDict()
        self.w_i1 = nn.ModuleDict()
        self.w_i2 = nn.ModuleDict()
        self.dropout = nn.Dropout(p=dropout)
        self.k1 = K1
        self.k2 = K2
        self.k3 = K3
        self.channel = 3
        self.relu = nn.ReLU()
        self.leakyrelu = nn.LeakyReLU(alpha)

        for i in range(self.channel):
            self.w_i1['weight_item%d' % (i)] = nn.Linear(self.emb_size, self.emb_size, bias=False)

        for i in range(self.layers):
            self.w_item['weight_item%d' % (i)] = nn.Linear(self.emb_size, self.emb_size, bias=False)

        #self.w_i1 = nn.Parameter(torch.Tensor(self.emb_size, self.emb_size))
        self.w_i2['weight_item0'] = nn.Linear(self.emb_size, self.k1, bias=False)
        self.w_i2['weight_item1'] = nn.Linear(self.emb_size, self.k2, bias=False)
        self.w_i2['weight_item2'] = nn.Linear(self.emb_size, self.k3, bias=False)
        self.w_i3 = nn.Parameter(torch.Tensor(self.emb_size, self.emb_size))


    def forward(self, adj, adjacency, embedding, channel):
        item_embeddings = embedding
        item_embedding_layer0 = item_embeddings
        final = [item_embedding_layer0]
        finalh = []
    
        for i in range(self.layers):
            item_embeddings = trans_to_cuda(self.w_item['weight_item%d' % i])(item_embeddings)
            item_embeddings = torch.sparse.mm(adjacency, item_embeddings)

            H1 = trans_to_cuda(self.w_i1['weight_item%d' % channel])(item_embeddings) + item_embeddings
            H1 = self.relu(H1)
            H1 = trans_to_cuda(self.w_i2['weight_item%d' % channel])(H1)
            H1 = torch.softmax(H1, dim=1)  # shape: [n_node, K]

            h = H1.T.mul(adj)  # shape: [n_node, K]
            degree = torch.sum(h, dim=0)
            inverse_degree = torch.zeros_like(degree)
            nonzero_degree = degree != 0
            inverse_degree[nonzero_degree] = torch.reciprocal(
                degree[nonzero_degree]
            )
            h = h.mul(inverse_degree)
        
            h = h @ item_embeddings  # shape: [K, emb_size]
            h = H1 @ h  # shape: [n_node, emb_size]
            item_embeddings = h + item_embeddings
            final.append(F.normalize(item_embeddings, dim=-1, p=2))
            finalh.append(F.normalize(h, dim=-1, p=2))

        item_embeddings = torch.sum(torch.stack(final), 0) / (self.layers + 1)
        hs = torch.sum(torch.stack(finalh), 0) / (self.layers)
        return item_embeddings, hs

class MDHG(Module):
    def __init__(self, R, adj1, adj2, adjacency, adjacency_T, adjacency1, R1, n_node, lr, layers, l2, beta,lam,eps, dataset, K1, K2, K3, dropout, alpha, emb_size=100, batch_size=100):
        super(MDHG, self).__init__()
        self.emb_size = emb_size
        self.batch_size = batch_size
        self.n_node = n_node
        self.dataset = dataset
        self.L2 = l2
        self.lr = lr
        self.layers = layers
        self.beta = beta
        self.lam = lam
        self.eps = eps
        self.K1 = K1
        self.K2 = K2
        self.K3 = K3
        self.alpha = alpha
        self.w_k = 10
        self.num = 5000
        self.adjacency = trans_to_cuda(self.trans_adj(adjacency))
        self.adjacency_T = trans_to_cuda(self.trans_adj(adjacency_T))
        self.adjacency1 = trans_to_cuda(self.trans_adj(adjacency1))
        self.adj1 = torch.cuda.FloatTensor(adj1)
        self.adj2 = torch.cuda.FloatTensor(adj2)
        self.R = torch.cuda.FloatTensor(R)
        self.R1 = torch.cuda.FloatTensor(R1)
        self.lamb = 0.0001
        self.embedding1 = nn.Embedding(self.n_node, self.emb_size)
        self.embedding2 = nn.Embedding(self.n_node, self.emb_size)
        self.embedding3 = nn.Embedding(self.n_node, self.emb_size)
        self.pos_len = 200
        if self.dataset == 'retailrocket':
            self.pos_len = 300
        self.pos_embedding = nn.Embedding(self.pos_len, self.emb_size)
        self.ItemGraph = ItemConv(self.layers, self.K1, self.K2, self.K3, dropout, self.alpha)
        self.w_1 = nn.Parameter(torch.Tensor(2 * self.emb_size, self.emb_size))
        self.w_11 = nn.Parameter(torch.Tensor(2 * self.emb_size, self.emb_size))
        self.w_2 = nn.Parameter(torch.Tensor(self.emb_size, 1))
        self.w_3 = nn.Parameter(torch.Tensor(2 * self.emb_size, self.emb_size))
        self.w_i = nn.Linear(self.emb_size, self.emb_size)
        self.w_s = nn.Linear(self.emb_size, self.emb_size)
        self.glu1 = nn.Linear(self.emb_size, self.emb_size, bias=True)
        self.glu2 = nn.Linear(self.emb_size, self.emb_size, bias=True)
        self.attn = nn.Parameter(torch.Tensor(1, self.emb_size))

        self.weights = {}
        self.attention = nn.Parameter(torch.Tensor(1, self.emb_size))
        self.attention_mat = nn.Parameter(torch.Tensor(self.emb_size, self.emb_size))

        self.Wa = nn.Parameter(torch.Tensor(10, self.emb_size + 1, self.emb_size))
        self.Wb = nn.Parameter(torch.Tensor(10, self.emb_size + 1, self.emb_size))
        self.Wc = nn.Parameter(torch.Tensor(10, self.emb_size + 1, self.emb_size))
        self.Wf = nn.Parameter(torch.Tensor(1, 10))
        self.bias = nn.Parameter(torch.Tensor(1, 100))

        self.w_hh = nn.Parameter(torch.Tensor(self.emb_size, self.emb_size))

        self.adv_item = torch.cuda.FloatTensor(self.n_node, self.emb_size).fill_(0).requires_grad_(True)
        self.adv_sess = torch.cuda.FloatTensor(self.n_node, self.emb_size).fill_(0).requires_grad_(True)
        self.loss_function = nn.CrossEntropyLoss()

        self.optimizer = torch.optim.Adam(self.parameters(), lr=self.lr)
        self.init_parameters()

    def init_parameters(self):
        stdv = 1.0 / math.sqrt(self.emb_size)
        for weight in self.parameters():
            weight.data.uniform_(-stdv, stdv)

    def trans_adj(self, adjacency):
        values = adjacency.data
        indices = np.vstack((adjacency.row, adjacency.col))
        i = torch.LongTensor(indices)
        v = torch.FloatTensor(values)
        shape = adjacency.shape
        adjacency = torch.sparse.FloatTensor(i, v, torch.Size(shape))
        return adjacency

    def generate_sess_emb(self, item_embedding, session_item, session_len, reversed_sess_item, mask):

        zeros = torch.cuda.FloatTensor(1, self.emb_size).fill_(0)
        # zeros = torch.zeros(1, self.emb_size)
        item_embedding = torch.cat([zeros, item_embedding], 0)
        get = lambda i: item_embedding[reversed_sess_item[i]]
        seq_h = torch.cuda.FloatTensor(self.batch_size, list(reversed_sess_item.shape)[1], self.emb_size).fill_(0)
        # seq_h = torch.zeros(self.batch_size, list(reversed_sess_item.shape)[1], self.emb_size)
        for i in torch.arange(session_item.shape[0]):
            seq_h[i] = get(i)
        hs = torch.div(torch.sum(seq_h, 1), session_len)
        mask = mask.float().unsqueeze(-1)
        len = seq_h.shape[1]
        pos_emb = self.pos_embedding.weight[:len]
        pos_emb = pos_emb.unsqueeze(0).repeat(self.batch_size, 1, 1)

        hs = hs.unsqueeze(-2).repeat(1, len, 1)
        nh = torch.matmul(torch.cat([pos_emb, seq_h], -1), self.w_1)
        nh = torch.tanh(nh)
        nh = torch.sigmoid(self.glu1(nh) + self.glu2(hs))
        beta = torch.matmul(nh, self.w_2)
        beta = beta * mask
        select = torch.sum(beta * seq_h, 1)

        return select

    def generate_sess_emb_npos(self, item_embedding, session_item, session_len, reversed_sess_item, mask):
        zeros = torch.cuda.FloatTensor(1, self.emb_size).fill_(0)
        # zeros = torch.zeros(1, self.emb_size)
        item_embedding = torch.cat([zeros, item_embedding], 0)
        get = lambda i: item_embedding[reversed_sess_item[i]]
        seq_h = torch.cuda.FloatTensor(self.batch_size, list(reversed_sess_item.shape)[1], self.emb_size).fill_(0)
        # seq_h = torch.zeros(self.batch_size, list(reversed_sess_item.shape)[1], self.emb_size)
        for i in torch.arange(session_item.shape[0]):
            seq_h[i] = get(i)
        hs = torch.div(torch.sum(seq_h, 1), session_len)
        mask = mask.float().unsqueeze(-1)
        len = seq_h.shape[1]

        hs = hs.unsqueeze(-2).repeat(1, len, 1)
        nh = torch.sigmoid(self.glu1(seq_h) + self.glu2(hs))
        beta = torch.matmul(nh, self.w_2)
        beta = beta * mask
        select = torch.sum(beta * seq_h, 1)
        return select


    def cross_view(self, hidden1, hidden2, hidden3):

        channel_embeddings = [hidden1, hidden2, hidden3]
        weights = []
        for embedding in channel_embeddings:
            weights.append(torch.sum(
                torch.mul(self.attention, torch.matmul(embedding, self.attention_mat)), 1))
        weights = torch.stack((weights[0],weights[1],weights[2]),dim=0)

        score = torch.softmax(torch.transpose(weights, 1, 0), dim=-1)
        mixed_embeddings = 0
        for i in range(len(weights)):
            mixed_embeddings += torch.transpose(torch.mul(torch.transpose(score, 1, 0)[i], torch.transpose(channel_embeddings[i], 1, 0)), 1, 0)
        return mixed_embeddings, score

    def write_to_file(self, recommended_items, filename):
        with open(filename, 'a') as file:
            for session in recommended_items:
                file.write(','.join(map(str, session.tolist())) + '\n')

    def forward(self, session_item, session_len, reversed_sess_item, mask, epoch, tar, train):

        def score(x1, x2):
            # return torch.sum(torch.mul(x1, x2), dim=1)
            return torch.mean((x1 - x2) ** 2)

        def row_shuffle(x, size):
            id = torch.randperm(size)
            return x[id, :].view(x.size())

        if train:
            
            item_embeddings_1, h_1 = self.ItemGraph(self.adj1, self.adjacency, self.embedding1.weight, 0)
            item_embeddings_2, h_2 = self.ItemGraph(self.adj2, self.adjacency_T, self.embedding2.weight, 1)
            item_embeddings_3, h_3 = self.ItemGraph(self.R1, self.adjacency1, self.embedding3.weight, 2)
            
            item_embeddings_1 = F.normalize(item_embeddings_1, dim=-1, p=2)
            item_embeddings_2 = F.normalize(item_embeddings_2, dim=-1, p=2)
            item_embeddings_3 = F.normalize(item_embeddings_3, dim=-1, p=2)
            
            item_embeddings_i, self.scores = self.cross_view(item_embeddings_1, item_embeddings_2, item_embeddings_3)

            if self.dataset == 'Tmall':
                # for Tmall dataset, we do not use position embedding to learn temporal order
                sess_emb_i = self.generate_sess_emb_npos(item_embeddings_i, session_item, session_len,reversed_sess_item, mask)
            else:
                sess_emb_i = self.generate_sess_emb(item_embeddings_i, session_item, session_len, reversed_sess_item, mask)
            sess_emb_i = self.w_k * F.normalize(sess_emb_i, dim=-1, p=2)
            item_embeddings_i = F.normalize(item_embeddings_i, dim=-1, p=2)
            scores_item = torch.mm(sess_emb_i, torch.transpose(item_embeddings_i, 1, 0))
            loss_item = self.loss_function(scores_item, tar)
            # print(loss_item.item())

            h_1 = h_1[session_item - 1]
            h_2 = h_2[session_item - 1]
            h_3 = h_3[session_item - 1]

            pos = score(h_1, h_2)
            neg1 = score(row_shuffle(h_1, self.batch_size), h_2)
            local_loss1 = torch.sum(-torch.log(torch.sigmoid(pos - neg1)))
            pos = score(h_2, h_3)
            neg2 = score(row_shuffle(h_2, self.batch_size), h_3)
            local_loss2 = torch.sum(-torch.log(torch.sigmoid(pos - neg2)))
            pos = score(h_1, h_3)
            neg3 = score(row_shuffle(h_1, self.batch_size), h_3)
            local_loss3 = torch.sum(-torch.log(torch.sigmoid(pos - neg3)))

            con_loss = self.lam * (local_loss1 + local_loss2 + local_loss3)

        else:
            item_embeddings_1, h_1 = self.ItemGraph(self.adj1, self.adjacency, self.embedding1.weight, 0)
            item_embeddings_2, h_2 = self.ItemGraph(self.adj2, self.adjacency_T, self.embedding2.weight, 1)
            item_embeddings_3, h_3 = self.ItemGraph(self.R1, self.adjacency1, self.embedding3.weight, 2)
            
            item_embeddings_1 = F.normalize(item_embeddings_1, dim=-1, p=2)
            item_embeddings_2 = F.normalize(item_embeddings_2, dim=-1, p=2)
            item_embeddings_3 = F.normalize(item_embeddings_3, dim=-1, p=2)

            item_embeddings_i, self.scores = self.cross_view(item_embeddings_1, item_embeddings_2, item_embeddings_3)

            if self.dataset == 'Tmall':
                # for Tmall dataset, we do not use position embedding to learn temporal order
                sess_emb_i = self.generate_sess_emb_npos(item_embeddings_i, session_item, session_len,
                                                         reversed_sess_item, mask)
            else:
                sess_emb_i = self.generate_sess_emb(item_embeddings_i, session_item, session_len, reversed_sess_item,
                                                    mask)
            sess_emb_i = self.w_k * F.normalize(sess_emb_i, dim=-1, p=2)
            item_embeddings_i = F.normalize(item_embeddings_i, dim=-1, p=2)
            scores_item = torch.mm(sess_emb_i, torch.transpose(item_embeddings_i, 1, 0))
            loss_item = self.loss_function(scores_item, tar)

            con_loss = 0
        return con_loss, loss_item, scores_item, 0


def forward(model, i, data, epoch, train):
    tar, session_len, session_item, reversed_sess_item, mask = data.get_slice(i)
    session_item = trans_to_cuda(torch.Tensor(session_item).long())
    session_len = trans_to_cuda(torch.Tensor(session_len).long())
    tar = trans_to_cuda(torch.Tensor(tar).long())
    mask = trans_to_cuda(torch.Tensor(mask).long())
    reversed_sess_item = trans_to_cuda(torch.Tensor(reversed_sess_item).long())
    con_loss, loss_item, scores_item, loss_diff = model(session_item, session_len, reversed_sess_item, mask, epoch,tar, train)
    return tar, scores_item, con_loss, loss_item, loss_diff

@jit(nopython=True)
def find_k_largest(K, candidates):
    n_candidates = []
    for iid,score in enumerate(candidates[:K]):
        n_candidates.append((iid, score))
    n_candidates.sort(key=lambda d: d[1], reverse=True)
    k_largest_scores = [item[1] for item in n_candidates]
    ids = [item[0] for item in n_candidates]
    # find the N biggest scores
    for iid,score in enumerate(candidates):
        ind = K
        l = 0
        r = K - 1
        if k_largest_scores[r] < score:
            while r >= l:
                mid = int((r - l) / 2) + l
                if k_largest_scores[mid] >= score:
                    l = mid + 1
                elif k_largest_scores[mid] < score:
                    r = mid - 1
                if r < l:
                    ind = r
                    break
        # move the items backwards
        if ind < K - 2:
            k_largest_scores[ind + 2:] = k_largest_scores[ind + 1:-1]
            ids[ind + 2:] = ids[ind + 1:-1]
        if ind < K - 1:
            k_largest_scores[ind + 1] = score
            ids[ind + 1] = iid
    return ids#,k_largest_scores


def _build_evaluation_ownership_masks(slices, expected_count):
    expected_count = int(expected_count)
    if expected_count < 0:
        raise ValueError('expected_count must be non-negative.')

    normalized_slices = []
    owners = [None] * expected_count
    for batch_index, batch_indices in enumerate(slices):
        normalized_indices = np.asarray(batch_indices, dtype=np.int64).reshape(-1)
        normalized_slices.append(normalized_indices)
        for row_index, sample_index in enumerate(normalized_indices):
            sample_index = int(sample_index)
            if sample_index < 0 or sample_index >= expected_count:
                raise RuntimeError(
                    'Invalid test sample index %d while assigning evaluation ownership; '
                    'valid range is [0, %d).'
                    % (sample_index, expected_count)
                )
            # Data.generate_batch overlaps the tail with the preceding batch.
            # The last occurrence owns evaluation/export for that sample.
            owners[sample_index] = (batch_index, row_index)

    missing = [sample_index for sample_index, owner in enumerate(owners) if owner is None]
    if missing:
        raise RuntimeError(
            'Evaluation ownership is missing %d test indices; first missing index=%d.'
            % (len(missing), missing[0])
        )

    ownership_masks = []
    ownership_counts = np.zeros(expected_count, dtype=np.int64)
    for batch_index, batch_indices in enumerate(normalized_slices):
        ownership_mask = np.zeros(len(batch_indices), dtype=np.bool_)
        for row_index, sample_index in enumerate(batch_indices):
            sample_index = int(sample_index)
            if owners[sample_index] == (batch_index, row_index):
                ownership_mask[row_index] = True
                ownership_counts[sample_index] += 1
        ownership_masks.append(ownership_mask)

    invalid = np.flatnonzero(ownership_counts != 1)
    if len(invalid) > 0:
        sample_index = int(invalid[0])
        raise RuntimeError(
            'Evaluation ownership must select each test index exactly once; '
            'index %d was selected %d times.'
            % (sample_index, int(ownership_counts[sample_index]))
        )
    return ownership_masks


def _select_owned_evaluation_rows(batch_indices, ownership_mask, targets, scores):
    batch_indices = np.asarray(batch_indices, dtype=np.int64).reshape(-1)
    ownership_mask = np.asarray(ownership_mask, dtype=np.bool_).reshape(-1)
    batch_size = len(batch_indices)
    if len(ownership_mask) != batch_size:
        raise RuntimeError(
            'Evaluation ownership mask length does not match batch index count: %d != %d.'
            % (len(ownership_mask), batch_size)
        )
    if int(targets.shape[0]) != batch_size or int(scores.shape[0]) != batch_size:
        raise RuntimeError(
            'Evaluation batch rows do not match generated batch indices: '
            'targets=%d scores=%d indices=%d.'
            % (int(targets.shape[0]), int(scores.shape[0]), batch_size)
        )

    owned_positions = np.flatnonzero(ownership_mask)
    owned_positions_tensor = torch.as_tensor(
        owned_positions,
        dtype=torch.long,
        device=scores.device,
    )
    return (
        batch_indices[owned_positions],
        targets.index_select(0, owned_positions_tensor.to(targets.device)),
        scores.index_select(0, owned_positions_tensor),
    )


def _store_indexed_rankings(indexed_rankings, batch_indices, batch_rankings):
    batch_indices = list(batch_indices)
    batch_rankings = list(batch_rankings)
    if len(batch_indices) != len(batch_rankings):
        raise RuntimeError(
            'Top-k ranking batch length does not match canonical index count: %d != %d.'
            % (len(batch_rankings), len(batch_indices))
        )
    for sample_index, ranking in zip(batch_indices, batch_rankings):
        sample_index = int(sample_index)
        if sample_index < 0 or sample_index >= len(indexed_rankings):
            raise RuntimeError(
                'Invalid test sample index %d during top-k export; valid range is [0, %d).'
                % (sample_index, len(indexed_rankings))
            )
        ranking = [int(item) for item in ranking]
        existing = indexed_rankings[sample_index]
        if existing is not None:
            raise RuntimeError(
                'Canonical evaluation ownership produced a duplicate top-k ranking for '
                'test index %d.'
                % sample_index
            )
        indexed_rankings[sample_index] = ranking


def _write_indexed_rankings(
    prediction_output_path,
    indexed_rankings,
    requested_topk,
    n_node,
    expected_count,
    epoch=None,
):
    if int(requested_topk) <= 0:
        raise ValueError('requested_topk must be a positive integer.')
    if len(indexed_rankings) != int(expected_count):
        raise RuntimeError(
            'Top-k prediction storage length does not match the test dataset length: %d != %d.'
            % (len(indexed_rankings), int(expected_count))
        )
    missing = [index for index, ranking in enumerate(indexed_rankings) if ranking is None]
    if missing:
        raise RuntimeError(
            'Top-k prediction export is missing %d test indices; first missing index=%d.'
            % (len(missing), missing[0])
        )
    rankings = list(indexed_rankings)
    if len(rankings) != int(expected_count):
        raise RuntimeError(
            'Top-k prediction count does not match the test dataset length: %d != %d.'
            % (len(rankings), int(expected_count))
        )
    effective_topk = min(int(requested_topk), int(n_node))
    for row_index, ranking in enumerate(rankings):
        if len(ranking) != effective_topk:
            raise RuntimeError(
                'Top-k ranking length mismatch at test index %d: expected %d, got %d.'
                % (row_index, effective_topk, len(ranking))
            )
        if any(item < 1 or item > n_node for item in ranking):
            raise RuntimeError(
                'Top-k ranking at test index %d contains an item outside 1..%d.'
                % (row_index, n_node)
            )
    output_path = Path(prediction_output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
            'topk': effective_topk,
            'requested_topk': int(requested_topk),
            'n_node': int(n_node),
            'test_count': int(expected_count),
            'prediction_count': len(rankings),
            'rankings': rankings,
    }
    if epoch is not None:
        payload['epoch'] = int(epoch)
    with output_path.open('w', encoding='utf-8') as handle:
        json.dump(payload, handle)


def _append_epoch_metrics(path, payload):
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open('a', encoding='utf-8') as handle:
        handle.write(json.dumps(payload, sort_keys=True) + '\n')


def prepare_diagnostic_outputs(epoch_metrics_output_path, per_epoch_prediction_dir):
    if epoch_metrics_output_path is not None:
        metrics_path = Path(epoch_metrics_output_path)
        metrics_path.parent.mkdir(parents=True, exist_ok=True)
        metrics_path.write_text('', encoding='utf-8')
    if per_epoch_prediction_dir is not None:
        prediction_dir = Path(per_epoch_prediction_dir)
        prediction_dir.mkdir(parents=True, exist_ok=True)
        for stale_path in prediction_dir.glob('epoch_*_topk.json'):
            if stale_path.is_file():
                stale_path.unlink()
        for stale_path in prediction_dir.glob('epoch_*_predictions.json'):
            if stale_path.is_file():
                stale_path.unlink()


def train_test(
    model,
    train_data,
    test_data,
    epoch,
    prediction_output_path=None,
    requested_topk=50,
    epoch_metrics_output_path=None,
    per_epoch_prediction_dir=None,
):
    train_started_at = datetime.datetime.now()
    print('start training: ', train_started_at)
    total_loss = 0.0
    slices = train_data.generate_batch(model.batch_size)
    train_batch_count = len(slices)
    for i in tqdm(slices):
        model.zero_grad()
        tar, scores_item, con_loss, loss_item, loss_diff = forward(model, i, train_data, epoch, train=True)
        loss = loss_item + con_loss + loss_diff
        loss.backward()
        model.optimizer.step()
        total_loss += loss.item()
    print('\tLoss:\t%.3f' % total_loss)
    top_K = [5, 10, 20, 50]
    metrics = {}
    for K in top_K:
        metrics['hit%d' % K] = []
        metrics['mrr%d' % K] = []
        metrics['ndcg%d' % K] = []
    prediction_started_at = datetime.datetime.now()
    print('start predicting: ', prediction_started_at)

    model.eval()
    slices = test_data.generate_batch(model.batch_size)
    test_batch_count = len(slices)
    ownership_masks = _build_evaluation_ownership_masks(slices, len(test_data.raw))
    should_export_rankings = (
        prediction_output_path is not None or per_epoch_prediction_dir is not None
    )
    indexed_rankings = [None] * len(test_data.raw) if should_export_rankings else None
    effective_topk = min(int(requested_topk), int(model.n_node))
    all_scores_finite = True
    evaluated_sample_count = 0
    for i, ownership_mask in tqdm(zip(slices, ownership_masks), total=len(slices)):
        tar, scores_item, con_loss, loss_item, loss_diff = forward(model, i, test_data, epoch, train=False)
        owned_indices, tar, scores_item = _select_owned_evaluation_rows(
            i,
            ownership_mask,
            tar,
            scores_item,
        )
        evaluated_sample_count += len(owned_indices)
        scores_finite = bool(torch.isfinite(scores_item).all().item())
        all_scores_finite = all_scores_finite and scores_finite
        if not scores_finite and (
            epoch_metrics_output_path is not None or indexed_rankings is not None
        ):
            raise RuntimeError(
                'MDHG produced non-finite item scores during diagnostic evaluation; '
                'refusing to write invalid metrics or top-k rankings.'
            )
        if indexed_rankings is not None:
            _, topk_indices = torch.topk(scores_item, k=effective_topk, dim=1)
            external_rankings = (topk_indices + 1).detach().cpu().tolist()
            _store_indexed_rankings(indexed_rankings, owned_indices, external_rankings)
        scores = trans_to_cpu(scores_item).detach().numpy()
        index = []
        for idd in range(len(owned_indices)):
            index.append(find_k_largest(50, scores[idd]))
        index = np.array(index)
        tar = trans_to_cpu(tar).detach().numpy()
        for K in top_K:
            for prediction, target in zip(index[:, :K], tar):
                prediction_list = prediction.tolist()
                epsilon = 0.1 ** 10
                DCG = 0
                IDCG = 0
                for j in range(K):
                    if prediction_list[j] == target:
                        DCG += 1 / math.log2(j + 2)
                for j in range(min(1, K)):
                    IDCG += 1 / math.log2(j + 2)
                metrics['ndcg%d' % K].append(DCG / max(IDCG, epsilon))
                metrics['hit%d' % K].append(np.isin(target, prediction))
                if len(np.where(prediction == target)[0]) == 0:
                    metrics['mrr%d' % K].append(0)
                else:
                    metrics['mrr%d' % K].append(1 / (np.where(prediction == target)[0][0] + 1))
    if evaluated_sample_count != len(test_data.raw):
        raise RuntimeError(
            'Canonical evaluation row count does not match the test dataset length: %d != %d.'
            % (evaluated_sample_count, len(test_data.raw))
        )
    for K in top_K:
        for metric_name in ('hit', 'mrr', 'ndcg'):
            metric_count = len(metrics['%s%d' % (metric_name, K)])
            if metric_count != len(test_data.raw):
                raise RuntimeError(
                    '%s metric accumulation at K=%d did not use every canonical test row '
                    'exactly once: %d != %d.'
                    % (
                        metric_name.upper(),
                        K,
                        metric_count,
                        len(test_data.raw),
                    )
                )
    if prediction_output_path is not None:
        _write_indexed_rankings(
            prediction_output_path,
            indexed_rankings,
            requested_topk=requested_topk,
            n_node=model.n_node,
            expected_count=len(test_data.raw),
        )
    if per_epoch_prediction_dir is not None:
        per_epoch_path = (
            Path(per_epoch_prediction_dir)
            / ('epoch_%03d_predictions.json' % (int(epoch) + 1))
        )
        _write_indexed_rankings(
            per_epoch_path,
            indexed_rankings,
            requested_topk=requested_topk,
            n_node=model.n_node,
            expected_count=len(test_data.raw),
            epoch=int(epoch) + 1,
        )
    if epoch_metrics_output_path is not None:
        train_loss_total = float(total_loss)
        train_loss_mean_per_batch = train_loss_total / max(train_batch_count, 1)
        metric_payload = {
            'epoch': int(epoch) + 1,
            'train_loss': train_loss_total,
            'train_loss_total': train_loss_total,
            'train_loss_mean_per_batch': train_loss_mean_per_batch,
            'effective_topk': int(effective_topk),
            'requested_topk': int(requested_topk),
            'n_node': int(model.n_node),
            'train_batch_count': int(train_batch_count),
            'test_batch_count': int(test_batch_count),
            'evaluated_sample_count': int(evaluated_sample_count),
            'train_runtime_seconds': float(
                (prediction_started_at - train_started_at).total_seconds()
            ),
            'evaluation_runtime_seconds': float(
                (datetime.datetime.now() - prediction_started_at).total_seconds()
            ),
            'all_scores_finite': bool(all_scores_finite),
            'metric_scale': 'fraction',
        }
        for K in top_K:
            metric_payload['hit@%d' % K] = float(np.mean(metrics['hit%d' % K]))
            metric_payload['mrr@%d' % K] = float(np.mean(metrics['mrr%d' % K]))
            metric_payload['ndcg@%d' % K] = float(np.mean(metrics['ndcg%d' % K]))
        _append_epoch_metrics(epoch_metrics_output_path, metric_payload)
    return metrics, total_loss




