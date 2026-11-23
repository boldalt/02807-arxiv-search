#LSH with random hyperplanes and banding (Anton)    

import numpy as np


def build(X: np.ndarray, n_bands: int, rows: int, seed: int = 0):
    """
    Hash every row of X into buckets. 
    
    Argumentss:
        X: (n, d) float32 array of L2-normalised embeddings
        n_bands: number of bands
        rows: number of rows per band (total hyperplanes = n_bands * rows)
        seed: random seed for reproducibility
    
    Returns:
        dict with keys: 'X', 'hyperplanes', 'bands_hashtables', 'n_bands', 'rows'
    """
    X = np.asarray(X, dtype=np.float32)
    n, d = X.shape
    
    rng = np.random.default_rng(seed)
    
    # Generate random hyperplanes (n_bands * rows, d) from standard normal distribution
    n_hyperplanes = n_bands * rows
    hyperplanes = rng.standard_normal((n_hyperplanes, d)).astype(np.float32)
    
    # Compute bits: sign(X @ hyperplanes.T) → (n, n_hyperplanes) binary matrix
    bits = (np.sign(X @ hyperplanes.T) > 0).astype(np.uint8)  # (n, n_hyperplanes)
    
    # Split bits into bands: reshape to (n, n_bands, rows)
    bits_banded = bits.reshape(n, n_bands, rows)
    
    # Create one hash table per band
    # Each hash table: bit_pattern 
    bands_hashtables = []
    
    for band_idx in range(n_bands):
        band_bits = bits_banded[:, band_idx, :]  # (n, rows)
        
        hashtable = {}
        for row_idx in range(n):
            # Convert bit pattern to tuple for use as dictionary key
            bit_pattern = tuple(band_bits[row_idx])
            
            if bit_pattern not in hashtable:
                hashtable[bit_pattern] = []
            hashtable[bit_pattern].append(row_idx)
        
        bands_hashtables.append(hashtable)
    
    return {
        'X': X,
        'hyperplanes': hyperplanes,
        'bands_hashtables': bands_hashtables,
        'n_bands': n_bands,
        'rows': rows,
    }

########################################################################################################
def search(index, Q: np.ndarray, k: int = 10, exclude_indices: np.ndarray = None) -> np.ndarray:
    """
    Return (q, k) row indices into X: Candidates sharing a bucket, re-ranked.
    
    Arguments:
        index: dict returned by build()
        Q: (q, d) float32 array of query embeddings (L2-normalised)
        k: number of neighbours to return per query
        exclude_indices: optional (q,) row indices into X, one per query. Row
            exclude_indices[i] is never returned for query i (same as in ivf.search),
            so a query taken from X does not find itself.
    
    Returns:
        (q, k) array of row indices, padded with -1 if fewer than k candidates found
    """
    Q = np.asarray(Q, dtype=np.float32)
    q, d = Q.shape
    
    X = index['X']
    hyperplanes = index['hyperplanes']
    bands_hashtables = index['bands_hashtables']
    n_bands = index['n_bands']
    rows = index['rows']
    
    # Compute bits for queries: sign(Q @ hyperplanes.T) → (q, n_hyperplanes)
    query_bits = (np.sign(Q @ hyperplanes.T) > 0).astype(np.uint8)  # (q, n_bands * rows)
    
    # Split into bands: reshape to (q, n_bands, rows)
    query_bits_banded = query_bits.reshape(q, n_bands, rows)
    
    results = np.full((q, k), -1, dtype=np.int64)
    
    for query_idx in range(q):
        # Find all candidate row indices from all bands (union across bands)
        candidates = set()
        
        for band_idx in range(n_bands):
            # Get bit pattern for this query in this band
            bit_pattern = tuple(query_bits_banded[query_idx, band_idx, :])
            
            # Look up in hash table
            hashtable = bands_hashtables[band_idx]
            if bit_pattern in hashtable:
                candidates.update(hashtable[bit_pattern])
        
        # Exclude the query article itself, if indices are provided
        if exclude_indices is not None:
            candidates.discard(int(exclude_indices[query_idx]))
        
        # Re-rank candidates by exact dot product
        if len(candidates) > 0:
            candidates_list = np.array(list(candidates), dtype=np.int64)
            
            # Compute exact dot product: X[candidates] @ Q[query_idx]
            scores = X[candidates_list] @ Q[query_idx]
            
            # Sort by score (descending) and take top-k
            n_results = min(k, len(candidates_list))
            best_positions = np.argsort(-scores)[:n_results]
            
            results[query_idx, :n_results] = candidates_list[best_positions]
    
    return results
