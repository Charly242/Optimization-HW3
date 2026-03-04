import numpy as np 
import pandas as pd 

def f_val(x, Q, C):
   x = np.asarray(x) 
   return 21.0 * x.dot(Q.dot(x)) - C.dot(x) + 10.0
   
def grad(x, Q, C): 
   x = np.asarray(x)
   return 42.0 * Q.dot(x) - C

def exact_alpha_for_quadratic(g, Q):
   denom = 42.0 * g.dot(Q.dot(g))
   if abs(denom) < 1e-18:
        return 0.0
   return (g.dot(g)) / denom
   
def steepest_descent_exact(x0, Q, C, tol=1e-6, maxiter=10000):
    x = np.array(x0, dtype=float).copy()
    history = []
    for k in range(maxiter):
        g = grad(x, Q, C) 
        d = -g 
        nd = np.linalg.norm(d)
        fx = f_val(x, Q, C) 
        alpha = exact_alpha_for_quadratic(g, Q)
        history.append({
            'k': k,
            'x1': float(x[0]) if x.size>0 else 0.0,
            'x2': float(x[1]) if x.size>1 else 0.0,
            'd1': float(d[0]) if x.size>0 else 0.0,
            'd2': float(d[1]) if x.size>1 else 0.0,
            '||d||_2': float(nd),
            'alpha': float(alpha),
            'f(x)': float(fx)
        })
        if nd < tol:
            break
        x = x + alpha * d
    return history, x
    
x0_A = np.array([40.0, 20.0])  
Q_A  = np.array([[5.0, 2.0],
                 [2.0, 5.0]])
C_A  = np.array([6.0, 14.0]) 

x0_B = np.array([-100.0, 40.0])
Q_B  = np.array([[5.0, 16.0],
                 [16.0, 5.0]])
C_B  = np.array([6.0, -100.0])

cases = [
    ('Case A', x0_A, Q_A, C_A),
    ('Case B', x0_B, Q_B, C_B),
]

for name, x0, Q, C in cases:
    print("\n" + "="*70)
    print(f"{name}: steepest descent (exact line search) with tol=1e-6")
    print("-"*70)
    # Validate shapes
    n = x0.size
    assert Q.shape == (n,n), "Q must be n x n"
    assert C.size == n, "C must be length n"
    hist, x_star = steepest_descent_exact(x0, Q, C, tol=1e-6, maxiter=10000)
    df = pd.DataFrame(hist)

    df_round = df.copy()
    float_cols = ['x1','x2','d1','d2','||d||_2','alpha','f(x)']
    for c in float_cols:
        if c in df_round.columns:
            df_round[c] = df_round[c].map(lambda v: 0.0 if abs(v) < 5e-16 else v)
            df_round[c] = df_round[c].round(6)
 
    print(f"Number of iterations performed: {len(df_round)}")
    print(f"Final approximate minimizer x^* = {x_star}")
    print(f"Final function value f(x^*) = {f_val(x_star, Q, C):.8f}")

        print("\nFirst 10 iterations:")
    first10 = df_round.iloc[:10]
    if first10.shape[0] == 0:
        print("No iterations recorded.")
    else:
        print(first10.to_string(index=False))

    # Print last 10 rows
    print("\nLast 10 iterations:")
    last10 = df_round.iloc[-10:]
    print(last10.to_string(index=False))

    # Save to CSV
    csvname = f"steepest_history_{name.replace(' ', '_')}.csv"
    df.to_csv(csvname, index=False)
    print(f"\nFull history saved to: {csvname}")

print("\nDone.")       
