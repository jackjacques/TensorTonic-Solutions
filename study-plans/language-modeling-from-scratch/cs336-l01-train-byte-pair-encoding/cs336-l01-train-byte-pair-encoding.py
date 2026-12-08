def train_bpe(corpus: list[str], vocab_size: int) -> dict:
    """
    Returns a dictionary of learned vocab entries and ordered merges.
    """
    seqs = [list(s.encode("utf-8")) for s in corpus]
    vocab = {i : bytes([i]) for i in range(256)}
    merges = []
    while len(vocab) < vocab_size :
        count = {}
        for t in seqs :
            for i in range(len(t)-1):
                pair = (t[i], t[i + 1])
                count[pair] = count.get(pair, 0) + 1
        if len(count) == 0 : break
        left, right = max(count, key=lambda p: (count[p], vocab[p[0]], vocab[p[1]]))
        new_id = len(vocab)
        vocab[new_id] = vocab[left] + vocab[right]
        merges.append([left, right, new_id])
        for k in range(len(seqs)):
            t = seqs[k]
            new = []
            j = 0
            while j < len(t):
                if j + 1 < len(t) and t[j] == left and t[j + 1] == right:
                    new.append(new_id)
                    j += 2
                else:
                    new.append(t[j])
                    j +=1
            seqs[k] = new
    vocab_out = list([[i, list(vocab[i])] for i in range(256, len(vocab))])
    return {"vocab": vocab_out, "merges": merges}

            
        

    
