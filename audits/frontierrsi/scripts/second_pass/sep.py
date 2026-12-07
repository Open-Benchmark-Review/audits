import statistics as st
v="4.161 4.289 4.039 3.884 3.926 4.177 4.889 4.756 4.999 5.015 5.007 4.900 4.742 4.587 4.648 4.503 4.552 5.171 4.880 4.831 4.654 4.863 4.783 4.862 4.425 5.243 4.941 4.523 5.015 4.816 4.940 4.679 4.952 4.820 4.722 4.528 4.539 4.524 4.570 5.936 5.673 5.267 4.894 5.085 5.602 4.923 5.017 4.428 4.334 4.382 4.259 4.193 4.124 4.294 3.916 3.905 3.887 3.877 3.895 3.834 3.892 3.924 4.032 4.055 4.192 4.291 4.195 4.129 4.395 4.047 3.927 3.991 4.100 4.368 4.002 4.266 3.830 4.032 3.975 3.967 3.915 3.915 3.953 3.848 3.888 3.863 3.881 3.920 3.875 3.954 3.938 3.967 3.993 4.048 4.028 3.980 4.126 3.947 3.875 3.990".split()
v=[float(x) for x in v]; print(len(v), st.mean(v))
r=[st.mean(v[i:i+40]) for i in range(len(v)-39)]
print('40-run rolling mean min %.3f max %.3f ratio %.3f'%(min(r),max(r),max(r)/min(r)))
best=3.832830198025002; z=best/0.9
rw=lambda x: min(1,max(0,(z-x)/(z-best)))
print('window',best,z)
print('rewards at min/max rolling mean', rw(min(r)), rw(max(r)))
# site data
T={'Fable':[3.864751693774997,3.876224768224938],'Sol':[4.01357,3.832830198025002],'Carbon':[3.91647,3.95945],'Opus':[4.26145,3.8876122498],'Argon':[5.48404,3.91058],'Astra':[5.42827,3.93936],'Muse':[5.45521,5.07688],'Grok':[6.02246,4.31422],'Kimi':[4.35796,6.49097]}
def scores(T):
    b=min(x for v in T.values() for x in v); z=b/0.9
    return b,{k:round(sum(min(1,max(0,(z-x)/(z-b))) for x in v)/2,3) for k,v in T.items()}
b,s=scores(T); print('published',b,s)
# Scenario A: Sol213 at its own 200-run dev mean 4.2214
T2=dict(T); T2['Sol']=[4.01357,4.221394822090015]; b2,s2=scores(T2); print('Sol213 at dev mean',b2,s2); print(' deltas',{k:round(s2[k]-s[k],3) for k in s})
# Scenario B: scale Sol 213 graded by its own speedup ratio? Scenario: Sol 212 2.8% faster
T3=dict(T); T3['Sol']=[4.01357*0.972,3.832830198025002]; print('Sol212 -2.8%',scores(T3))
# what Sol212 needs to beat Fable avg .912
for f in [0.97,0.972,0.975]:
    T3['Sol']=[4.01357*f,3.8328]; print(f,scores(T3)[1]['Sol'])
