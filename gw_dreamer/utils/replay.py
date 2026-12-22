import torch
import numpy as np
import threading
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
import os
from typing import Dict, List, Tuple, Optional, Union
import uuid as uuid_module


class Chunk:
    """A chunk of sequential data with fixed capacity."""
    
    def __init__(self, capacity: int):
        self.capacity = capacity
        self.length = 0
        self.data = {}
        self.uuid = uuid_module.uuid4().bytes
        self.succ = None  # UUID of successor chunk
        
    def append(self, step: Dict[str, torch.Tensor]):
        """Append a step to the chunk."""
        if self.length == 0:
            # Initialize data structure
            for key, value in step.items():
                if isinstance(value, torch.Tensor):
                    shape = (self.capacity,) + value.shape
                    self.data[key] = torch.zeros(shape, dtype=value.dtype, device=value.device)
                else:
                    # Convert numpy arrays to tensors
                    tensor_val = torch.from_numpy(value) if isinstance(value, np.ndarray) else torch.tensor(value)
                    shape = (self.capacity,) + tensor_val.shape
                    self.data[key] = torch.zeros(shape, dtype=tensor_val.dtype, device=tensor_val.device)
        
        # Add the step
        for key, value in step.items():
            if isinstance(value, torch.Tensor):
                self.data[key][self.length] = value
            else:
                tensor_val = torch.from_numpy(value) if isinstance(value, np.ndarray) else torch.tensor(value)
                self.data[key][self.length] = tensor_val
                
        self.length += 1
    
    def slice(self, start: int, length: int) -> Dict[str, torch.Tensor]:
        """Get a slice of the chunk."""
        return {key: value[start:start + length] for key, value in self.data.items()}
    
    def update(self, start: int, length: int, values: Dict[str, torch.Tensor]):
        """Update a slice of the chunk."""
        for key, value in values.items():
            if key in self.data:
                if isinstance(value, torch.Tensor):
                    self.data[key][start:start + length] = value
                else:
                    tensor_val = torch.from_numpy(value) if isinstance(value, np.ndarray) else torch.tensor(value)
                    self.data[key][start:start + length] = tensor_val
    
    @property
    def size(self) -> int:
        return self.capacity
    
    @property
    def nbytes(self) -> int:
        """Estimate memory usage."""
        total = 0
        for tensor in self.data.values():
            total += tensor.numel() * tensor.element_size()
        return total
    
    def save(self, directory: str):
        """Save chunk to disk."""
        filename = f"chunk-{self.uuid.hex()}-{self.succ.hex() if self.succ else '0'*32}-{self.length}.pt"
        filepath = os.path.join(directory, filename)
        torch.save({
            'data': self.data,
            'length': self.length,
            'uuid': self.uuid,
            'succ': self.succ
        }, filepath)
        return filepath
    
    @classmethod
    def load(cls, filepath: str, error='raise'):
        """Load chunk from disk."""
        try:
            checkpoint = torch.load(filepath, map_location='cpu')
            chunk = cls(capacity=checkpoint['data'][list(checkpoint['data'].keys())[0]].shape[0])
            chunk.data = checkpoint['data']
            chunk.length = checkpoint['length']
            chunk.uuid = checkpoint['uuid']
            chunk.succ = checkpoint['succ']
            return chunk
        except Exception as e:
            if error == 'none':
                return None
            raise e


class UniformSelector:
    """Uniform random selector for replay buffer."""
    
    def __init__(self, seed: int = 0):
        self.rng = np.random.RandomState(seed)
        self.items = {}
    
    def __setitem__(self, itemid: int, stepids: torch.Tensor):
        self.items[itemid] = stepids
    
    def __delitem__(self, itemid: int):
        if itemid in self.items:
            del self.items[itemid]
    
    def __call__(self) -> int:
        """Sample a random item."""
        itemids = list(self.items.keys())
        return self.rng.choice(itemids)
    
    def prioritize(self, stepids: torch.Tensor, priorities: torch.Tensor):
        """For compatibility - uniform selector ignores priorities."""
        pass


class MinSizeLimiter:
    """Rate limiter that ensures minimum buffer size."""
    
    def __init__(self, min_size: int):
        self.min_size = min_size
        self.num_items = 0
    
    def want_insert(self, reason=False):
        return True, "Always allow inserts"
    
    def want_sample(self, reason=False):
        allowed = self.num_items >= self.min_size
        reason_str = f"Items: {self.num_items}, Min: {self.min_size}"
        return allowed, reason_str
    
    def insert(self):
        self.num_items += 1
    
    def remove(self):
        self.num_items = max(0, self.num_items - 1)
    
    def sample(self):
        pass
    
    def save(self):
        return {'num_items': self.num_items}
    
    def load(self, data):
        self.num_items = data.get('num_items', 0)


class PyTorchReplayBuffer:
    """
    PyTorch implementation of DreamerV3 replay buffer with (Time, Batch, Dim) output format.
    
    Args:
        length: If 0, stores full episodes/chunks. If > 0, stores fixed-length sequences.
                In DreamerV3, this is typically 0, and sequence length is specified during sampling.
    """
    
    def __init__(
        self,
        length: int = 65,
        capacity: Optional[int] = None,
        directory: Optional[str] = None,
        chunk_size: int = 1024,
        min_size: int = 1,
        online: bool = True,
        seed: int = 0,
        device: str = 'cpu'
    ):
        self.length = length
        self.capacity = capacity
        self.chunk_size = chunk_size
        self.device = device
        self.empty = True
        
        # Selector and limiter
        self.sampler = UniformSelector(seed)
        self.limiter = MinSizeLimiter(min_size)
        
        # Storage
        self.chunks = {}
        self.refs = {}
        self.refs_lock = threading.RLock()
        
        # Items mapping
        self.items = {}  # itemid -> (chunkid, index)
        self.fifo = deque()
        self.itemid = 0
        
        # Current chunks for each worker
        self.current = {}  # worker -> (chunkid, index)
        self.streams = defaultdict(deque)  # worker -> deque of (chunkid, index)
        
        # Online mode
        self.online = online
        if online:
            self.lengths = defaultdict(int)
            self.queue = deque()
        
        # Persistence
        self.directory = directory
        if directory:
            os.makedirs(directory, exist_ok=True)
            self.workers = ThreadPoolExecutor(4, 'replay_saver')
            self.saved = set()
        
        # Thread safety
        self.lock = threading.RLock()
        
        # Metrics
        self.metrics = {
            'samples': 0,
            'inserts': 0,
            'updates': 0,
        }
    
    def __len__(self):
        return len(self.items)
    
    def stats(self):
        """Get buffer statistics."""
        chunk_nbytes = sum(chunk.nbytes for chunk in self.chunks.values())
        return {
            'items': len(self.items),
            'chunks': len(self.chunks),
            'streams': len(self.streams),
            'ram_gb': chunk_nbytes / (1024 ** 3),
            'inserts': self.metrics['inserts'],
            'samples': self.metrics['samples'],
            'updates': self.metrics['updates'],
        }
    
    def add(self, step: Dict[str, Union[torch.Tensor, np.ndarray]], worker: int = 0):
        """Add a step to the replay buffer."""
        with self.lock:
            # Convert to tensors and move to device
            step = {k: v for k, v in step.items() if not k.startswith('log_')}
            processed_step = {}
            for k, v in step.items():
                if isinstance(v, torch.Tensor):
                    processed_step[k] = v.to(self.device)
                elif isinstance(v, np.ndarray):
                    processed_step[k] = torch.from_numpy(v).to(self.device)
                else:
                    processed_step[k] = torch.tensor(v).to(self.device)
            
            # Initialize chunk for worker if needed
            if worker not in self.current:
                chunk = Chunk(self.chunk_size)
                with self.refs_lock:
                    self.refs[chunk.uuid] = 1
                self.chunks[chunk.uuid] = chunk
                self.current[worker] = (chunk.uuid, 0)
            
            chunkid, index = self.current[worker]
            
            # Add stepid for tracking
            stepid_bytes = chunkid + index.to_bytes(4, 'big')
            processed_step['stepid'] = torch.frombuffer(
                bytearray(stepid_bytes), dtype=torch.uint8
            ).to(self.device)
            
            # Add step to chunk
            chunk = self.chunks[chunkid]
            assert chunk.length == index
            chunk.append(processed_step)
            
            # Add to stream
            stream = self.streams[worker]
            stream.append((chunkid, index))
            with self.refs_lock:
                self.refs[chunkid] += 1
            
            # Update current position
            index += 1
            if index < chunk.size:
                self.current[worker] = (chunkid, index)
            else:
                self._complete_chunk(chunk, worker)
            
            # Insert sequence if we have enough steps for the training sequence length
            if len(stream) >= self.length:
                self._wait_and_insert(stream)
                
                if self.online and self.lengths[worker] % self.length == 0:
                    chunkid, index = stream[0]  # Get the oldest item
                    self.queue.append((chunkid, index))
            
            if self.online:
                self.lengths[worker] += 1

            self.empty = False
    
    def sample(self, batch_size: int, sequence_length: Optional[int] = None) -> Dict[str, torch.Tensor]:
        """
        Sample a batch of sequences.
        
        Args:
            batch_size: Number of sequences to sample
            sequence_length: Length of sequences to sample. If None, uses self.length (default: 65)
        
        Returns data in (Time, Batch, *) format as requested.
        """
        # Use the buffer's default length (typically 65) if not specified
        seq_len = sequence_length or self.length
            
        with self.lock:
            if not self.limiter.want_sample()[0]:
                raise RuntimeError("Buffer does not have enough data to sample")
            
            sequences = []
            is_online_flags = []
            
            for _ in range(batch_size):
                seq, is_online = self._sample_sequence(seq_len)
                sequences.append(seq)
                is_online_flags.append(is_online)
            
            # Assemble batch with (Time, Batch, *) format
            batch = self._assemble_batch_time_first(sequences, seq_len)
            
            # Add online flags if in online mode
            if self.online:
                batch['is_online'] = torch.tensor(is_online_flags).unsqueeze(0).expand(
                    seq_len, batch_size
                ).to(self.device)
            
            self.metrics['samples'] += 1
            return batch
    
    def _sample_sequence(self, sequence_length: int) -> Tuple[Dict[str, torch.Tensor], bool]:
        """Sample a single sequence of the specified length."""
        while True:
            try:
                if self.online and self.queue:
                    chunkid, index = self.queue.popleft()
                    is_online = True
                else:
                    itemid = self.sampler()
                    chunkid, index = self.items[itemid]
                    is_online = False
                
                seq = self._get_sequence(chunkid, index, sequence_length)
                self.limiter.sample()
                return seq, is_online
            except KeyError:
                continue
    
    def _get_sequence(self, chunkid: bytes, index: int, sequence_length: int) -> Dict[str, torch.Tensor]:
        """Get a sequence of the specified length starting from the given position."""
        chunk = self.chunks[chunkid]
        available = chunk.length - index
        
        if available >= sequence_length:
            # Single chunk case
            return chunk.slice(index, sequence_length)
        else:
            # Multi-chunk case
            parts = [chunk.slice(index, available)]
            remaining = sequence_length - available
            
            while remaining > 0:
                chunk = self.chunks[chunk.succ]
                used = min(remaining, chunk.length)
                parts.append(chunk.slice(0, used))
                remaining -= used
            
            # Concatenate parts
            result = {}
            for key in parts[0].keys():
                tensors = [part[key] for part in parts]
                result[key] = torch.cat(tensors, dim=0)
            
            return result
    
    def _assemble_batch_time_first(self, sequences: List[Dict[str, torch.Tensor]], sequence_length: int) -> Dict[str, torch.Tensor]:
        """
        Assemble sequences into a batch with (Time, Batch, *) format.
        """
        batch_size = len(sequences)
        batch = {}
        
        for key in sequences[0].keys():
            # Get shape info from first sequence
            seq_tensor = sequences[0][key]
            time_steps = seq_tensor.shape[0]
            remaining_shape = seq_tensor.shape[1:]
            
            # Create batch tensor with (Time, Batch, *) shape
            batch_tensor = torch.zeros(
                (time_steps, batch_size) + remaining_shape,
                dtype=seq_tensor.dtype,
                device=seq_tensor.device
            )
            
            # Fill batch tensor
            for b, seq in enumerate(sequences):
                batch_tensor[:, b] = seq[key]
            
            batch[key] = batch_tensor
        
        return batch
    
    def _wait_and_insert(self, stream: deque):
        """Wait if necessary and insert a sequence."""
        # Insert sequences of the specified length (65 by default)
        chunkid, index = stream.popleft()
        self._insert_sequence(chunkid, index)
        self.metrics['inserts'] += 1
    
    def _insert_sequence(self, chunkid: bytes, index: int):
        """Insert a sequence start position into the sampler."""
        # Remove oldest item if at capacity
        while self.capacity and len(self.items) >= self.capacity:
            self._remove_sequence()
        
        itemid = self.itemid
        self.itemid += 1
        self.items[itemid] = (chunkid, index)
        
        # For the sampler, we just need to store the starting stepid
        # The actual sequence length will be determined at sampling time
        stepid_bytes = chunkid + index.to_bytes(4, 'big')
        stepid = torch.frombuffer(bytearray(stepid_bytes), dtype=torch.uint8).to(self.device)
        self.sampler[itemid] = stepid
        
        self.fifo.append(itemid)
        self.limiter.insert()
    
    def _remove_sequence(self):
        """Remove the oldest sequence."""
        itemid = self.fifo.popleft()
        del self.sampler[itemid]
        chunkid, index = self.items.pop(itemid)
        
        with self.refs_lock:
            self.refs[chunkid] -= 1
            if self.refs[chunkid] < 1:
                del self.refs[chunkid]
                chunk = self.chunks.pop(chunkid)
                if chunk.succ and chunk.succ in self.refs:
                    self.refs[chunk.succ] -= 1
        
        self.limiter.remove()
    
    def _complete_chunk(self, chunk: Chunk, worker: int):
        """Complete a chunk and create a successor."""
        succ = Chunk(self.chunk_size)
        with self.refs_lock:
            self.refs[chunk.uuid] -= 1
            self.refs[succ.uuid] = 2
        
        self.chunks[succ.uuid] = succ
        self.current[worker] = (succ.uuid, 0)
        chunk.succ = succ.uuid
        return succ
    
    def update(self, stepids: torch.Tensor, priorities: Optional[torch.Tensor] = None, **data):
        """Update stored data based on stepids."""
        if priorities is not None:
            self.sampler.prioritize(stepids, priorities)
        
        if data:
            # Implementation for updating stored data
            # This is complex and depends on your specific needs
            pass
        
        self.metrics['updates'] += stepids.numel()
    
    def save(self):
        """Save buffer state."""
        if self.directory:
            # Complete all current chunks
            for worker, (chunkid, _) in self.current.items():
                chunk = self.chunks[chunkid]
                if chunk.length > 0:
                    self._complete_chunk(chunk, worker)
            
            # Save chunks
            for chunk in self.chunks.values():
                if chunk.length > 0 and chunk.uuid not in self.saved:
                    self.saved.add(chunk.uuid)
                    chunk.save(self.directory)
        
        return {'limiter': self.limiter.save()}
    
    def load(self, data=None, directory=None):
        """Load buffer state."""
        load_dir = directory or self.directory
        if not load_dir or not os.path.exists(load_dir):
            return
        
        # Load chunks from disk
        chunk_files = [f for f in os.listdir(load_dir) if f.endswith('.pt')]
        chunks = []
        
        for filename in chunk_files:
            filepath = os.path.join(load_dir, filename)
            chunk = Chunk.load(filepath, error='none')
            if chunk:
                chunks.append(chunk)
        
        # Add loaded chunks to buffer
        with self.lock:
            self.saved.update([chunk.uuid for chunk in chunks])
            with self.refs_lock:
                for chunk in chunks:
                    self.chunks[chunk.uuid] = chunk
                    self.refs[chunk.uuid] = 0
            
            # Insert sequences from loaded chunks
            for chunk in reversed(chunks):
                num_sequences = max(0, chunk.length - self.sequence_length + 1)
                self.refs[chunk.uuid] += num_sequences
                if chunk.succ in self.refs:
                    self.refs[chunk.succ] += 1
                
                for index in range(num_sequences):
                    self._insert_sequence(chunk.uuid, index)
        
        if data and 'limiter' in data:
            self.limiter.load(data['limiter'])