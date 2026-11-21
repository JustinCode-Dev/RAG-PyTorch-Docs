import json


def MRR(rank):
    if not rank:
        return 0
    mrr = sum(1/r for r in rank if r is not None) / len(rank)
    return mrr

def recall_k(rank, k):
    if not rank:
        return 0.0
    recall_at_k = sum(1 for r in rank if r is not None and r <= k) / len(rank)
    return recall_at_k

if __name__ == "__main__":
    k = 3
    rank = [1, 2, None, 5]
    mrr = MRR(rank)
    print(mrr)
    
    recall = recall_k(rank, k)
    print(recall)