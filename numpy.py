import numpy as np

# Example arrays
arr = np.array([[1, 2, 3],
                [4, 5, 6],
                [7, 8, 9]])

a = np.array([1, 2, 3])
b = np.array([4, 5, 6])
mat = np.array([[1, 2], [3, 4]])   # for linear algebra

# -----------------------
# 1. Array Creation
# -----------------------
print(np.array([1, 2, 3]))         # Create array
# [1 2 3]

print(np.zeros((2, 3)))            # 2x3 zeros
# [[0. 0. 0.]
#  [0. 0. 0.]]

print(np.ones((3, 3)))             # 3x3 ones
# [[1. 1. 1.]
#  [1. 1. 1.]
#  [1. 1. 1.]]

print(np.empty((2, 2)))            # Empty (random garbage values)
# [[0. 0.]
#  [0. 0.]]   # (values may vary)

print(np.arange(0, 10, 2))         # Range 0–10 step 2
# [0 2 4 6 8]

print(np.linspace(0, 1, 5))        # 5 evenly spaced
# [0.   0.25 0.5  0.75 1.  ]

print(np.eye(3))                   # Identity
# [[1. 0. 0.]
#  [0. 1. 0.]
#  [0. 0. 1.]]

print(np.full((2, 2), 7))          # Fill with 7
# [[7 7]
#  [7 7]]

print(np.random.rand(2, 2))        # Random uniform
# [[0.12 0.55]
#  [0.88 0.33]]   # (values vary)

print(np.random.randn(2, 2))       # Random normal
# [[-0.53  1.22]
#  [ 0.34 -0.11]]  # (values vary)

print(np.random.randint(0, 10, (2, 2)))  # Random ints
# [[3 7]
#  [1 9]]   # (values vary)

# -----------------------
# 2. Array Inspection
# -----------------------
print(arr.shape)        # Shape
# (3, 3)

print(arr.ndim)         # Dimensions
# 2

print(arr.size)         # Total elements
# 9

print(arr.dtype)        # Data type
# int64 (may vary)

print(arr.itemsize)     # Bytes per element
# 8  (for int64)

print(arr.nbytes)       # Total bytes
# 72

# -----------------------
# 3. Reshaping
# -----------------------
print(arr.reshape(1, 9)) 
# [[1 2 3 4 5 6 7 8 9]]

print(arr.ravel())     
# [1 2 3 4 5 6 7 8 9]

print(arr.flatten())    
# [1 2 3 4 5 6 7 8 9]

print(arr.T)            
# [[1 4 7]
#  [2 5 8]
#  [3 6 9]]

# -----------------------
# 4. Indexing & Slicing
# -----------------------
print(arr[0])           
# [1 2 3]

print(arr[-1])          
# [7 8 9]

print(arr[1:3])         
# [[4 5 6]
#  [7 8 9]]

print(arr[::2])         
# [[1 2 3]
#  [7 8 9]]

print(arr[1, 2])        
# 6

print(arr[:, 1])        
# [2 5 8]

print(arr[1, :])        
# [4 5 6]

# -----------------------
# 5. Stacking & Splitting
# -----------------------
print(np.concatenate([a, b]))
# [1 2 3 4 5 6]

print(np.vstack((a, b)))
# [[1 2 3]
#  [4 5 6]]

print(np.hstack((a, b)))
# [1 2 3 4 5 6]

print(np.split(a, 3))
# [array([1]), array([2]), array([3])]

print(np.hsplit(arr, 3))
# [array([[1],
#         [4],
#         [7]]),
#  array([[2],
#         [5],
#         [8]]),
#  array([[3],
#         [6],
#         [9]])]

print(np.vsplit(arr, 3))
# [array([[1, 2, 3]]),
#  array([[4, 5, 6]]),
#  array([[7, 8, 9]])]

# -----------------------
# 6. Math Operations
# -----------------------
print(np.add(a, b))       
# [5 7 9]

print(np.subtract(a, b))  
# [-3 -3 -3]

print(np.multiply(a, b))  
# [ 4 10 18]

print(np.divide(a, b))    
# [0.25 0.4  0.5 ]

print(np.power(a, 2))     
# [1 4 9]

print(np.sqrt(a))         
# [1.         1.41421356 1.73205081]

print(np.exp(a))          
# [ 2.71828183  7.3890561  20.08553692]

print(np.log(a))          
# [0.         0.69314718 1.09861229]

print(np.log10(a))        
# [0.         0.30103    0.47712125]

# -----------------------
# 7. Statistics
# -----------------------
print(arr.min())          
# 1

print(arr.max())          
# 9

print(arr.sum())          
# 45

print(arr.mean())         
# 5.0

print(np.median(arr))     
# 5.0

print(arr.var())          
# 6.666...

print(arr.std())          
# 2.581...

print(np.percentile(arr, 50))  
# 5.0

print(np.corrcoef(a, b))      
# [[1. 1.]
#  [1. 1.]]

# -----------------------
# 8. Linear Algebra
# -----------------------
print(np.dot(a, b))        
# 32

print(np.matmul(mat, mat)) 
# [[ 7 10]
#  [15 22]]

print(np.linalg.inv(mat))  
# [[-2.   1. ]
#  [ 1.5 -0.5]]

print(np.linalg.det(mat))  
# -2.0000000000000004

print(np.linalg.eig(mat))  
# (array([-0.372...,  5.372...]),
#  array([[-0.824..., -0.416...],
#         [ 0.566..., -0.909...]]))

print(np.linalg.svd(mat))  
# (U, S, V) decomposition values

# -----------------------
# 9. Boolean & Conditions
# -----------------------
print(np.where(arr > 5, 1, 0))
# [[0 0 0]
#  [0 0 1]
#  [1 1 1]]

print(np.any(arr > 5))     
# True

print(np.all(arr > 0))     
# True

print(arr[arr > 5])        
# [6 7 8 9]

# -----------------------
# 10. Sorting & Searching
# -----------------------
print(np.sort(b))          
# [4 5 6]

b.sort(); print(b)         
# [4 5 6]

print(np.argsort(b))       
# [0 1 2]

print(np.argmax(arr))      
# 8

print(np.argmin(arr))      
# 0

print(np.nonzero(arr))     
# (array([0, 0, 0, 1, 1, 1, 2, 2, 2]), array([0, 1, 2, 0, 1, 2, 0, 1, 2]))

print(np.unique(arr))      
# [1 2 3 4 5 6 7 8 9]

# -----------------------
# 11. Copying & Saving
# -----------------------
b_copy = arr.copy()        
# [[1 2 3]
#  [4 5 6]
#  [7 8 9]]

np.save("file.npy", arr)   
print(np.load("file.npy")) 
# [[1 2 3]
#  [4 5 6]
#  [7 8 9]]

np.savetxt("file.txt", arr) 
print(np.loadtxt("file.txt")) 
# [[1. 2. 3.]
#  [4. 5. 6.]
#  [7. 8. 9.]]
