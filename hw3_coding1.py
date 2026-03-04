import numpy as np 
import pandas as  pd
import matplotlib.pyplot as plt 

H = np.array([[10.0, 4.0],
              [ 4.0, 2.0]])
b = np.array([-14.0, -6.0])
c = 20.0 

def f(x): 
    x = np.asarray(x)
    return 0.5 * x.dot(H.dot(x)) + b.dot(x) + c
    
def grad(x):
    x = np.asarray(x)
    return H.dot(x) + b
    
def exact_step_size_for_quadratic(g, H):
    # step for d = -g ; alpha = (g^T g) / (g^T H g)
    denom = g.dot(H.dot(g))
    if abs(denom) < 1e-16:
        return 0.0
    return (g.dot(g)) / denom

def steepest_descent_exact(x0, maxiter=200, tol=1e-12):
    x = x0.astype(float).copy()
    history = []
    for k in range(maxiter):
        g = grad(x)
        d = -g
        nd = np.linalg.norm(d)
        fx = f(x)
        alpha = exact_step_size_for_quadratic(g, H)
        history.append({
            'k': k,
            'x1': x[0],
            'x2': x[1],
            'd1': d[0],
            'd2': d[1],
            '||d||_2': nd,
            'alpha': alpha,
            'f(x)': fx
        })
        if nd < tol:
            break
        x = x + alpha * d
    return history, x
    
x0 = np.array([0.0, 10.0])

history, x_star = steepest_descent_exact(x0, maxiter=500, tol=1e-12)
df = pd.DataFrame(history)

# choose formatting similar to lecture tables (6 decimals)
df_display = df.copy()
float_cols = ['x1', 'x2', 'd1', 'd2', '||d||_2', 'alpha', 'f(x)']
df_display[float_cols] = df_display[float_cols].applymap(lambda v: 0.0 if abs(v) < 5e-17 else v)
pd.set_option('display.precision', 6)
pd.set_option('display.max_rows', None)

print(df_display.to_string(index=False))

df.to_csv('steepest_history.csv', index=False)
print("Saved CSV: steepest_history.csv")

xs = np.linspace(min(df['x1'].min() - 0.5, -1.0), max(df['x1'].max() + 0.5, 1.2), 400)
ys = np.linspace(min(df['x2'].min() - 0.5, -1.0), max(df['x2'].max() + 0.5, 11.0), 400)
X, Y = np.meshgrid(xs, ys)
Z = 0.5 * (H[0,0]*X**2 + 2*H[0,1]*X*Y + H[1,1]*Y**2) + b[0]*X + b[1]*Y + c

x_path = np.array([[r['x1'], r['x2']] for r in history])
fx_vals = np.array([r['f(x)'] for r in history])

plt.figure(figsize=(7,5))

levels = np.geomspace(max(1e-3, Z.min()+1e-6), Z.max()+1e-6, 30)
CS = plt.contour(X, Y, Z, levels=levels, cmap='viridis')
plt.clabel(CS, inline=1, fontsize=8, fmt='%.2f')
plt.plot(x_path[:,0], x_path[:,1], marker='o', linestyle='-',
         markersize=4, color='tab:blue', label='iterates')
plt.scatter([x0[0]], [x0[1]], marker='s', color='red', label='x^0')
plt.scatter([x_star[0]], [x_star[1]], marker='*', color='gold', s=120, label='final')
plt.xlabel('x1'); plt.ylabel('x2'); plt.title('Contour plot and steepest-descent path')
plt.legend(); plt.grid(True)
plt.savefig('contour_path.png', bbox_inches='tight', dpi=200)
print("Saved contour figure: contour_path.png")
plt.show()

plt.figure(figsize=(6,4))
plt.plot(df['k'], df['f(x)'], marker='o', linestyle='-')
plt.xlabel('k'); plt.ylabel('f(x^k)')
plt.title('Function value vs iteration')
plt.grid(True)
plt.savefig('f_vs_iter.png', bbox_inches='tight', dpi=200)
print("Saved f vs iter figure: f_vs_iter.png")
plt.show()

print("Final iterate approx:", x_star)
