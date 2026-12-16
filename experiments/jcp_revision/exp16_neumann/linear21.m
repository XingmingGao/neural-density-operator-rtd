function z=linear21(d,U,n,D,project)
% Local constant-damping diagnostics at a *stopped* state in absolute
% coordinates. D acts on the full vector U, including both contact entries.
if nargin<5, project=false; end
N=numel(U); assert(N==d.J+1 && isequal(size(D),[N N]));
a=d.varepsilon(1)/d.delta_x^2;
A=a*full(spdiags(repmat([1 -2 1],N,1),-1:1,N,N));
A(1,2)=2*a; A(N,N-1)=2*a;
assert(norm(d.w.*A-(d.w.*A).',inf)<1e-13 && norm(A*ones(N,1),inf)<1e-13);
[du,r,net,R]=rtd_step(d,U,n,"N");
B=A-diag(n*d.q^2/d.kt); J=A+d.q^2*D;
assert(norm(B*du-R,inf)<1e-10 && norm(A*U+d.q^2*(n-d.NX)-R,inf)<1e-10);
M=B\J;
H=eye(N)-.5*M;
Hstop=H-.5*(B\((d.q^2/d.kt*du).*D));
ev=eig(H);
z=struct('U',U,'n',n,'D',D,'B',B,'J',J,'R',R,'du',du,'r',r,'net',net,'H',H,...
    'rho',max(abs(ev)),'rho_full',max(abs(2*ev-1)),'rho_stopped',max(abs(eig(Hstop))),...
    'norm2',norm(H,2),'normInf',norm(H,inf),'condJ',cond(J),'mb',norm(D+diag(n/d.kt),2)/norm(D,2),...
    'rho_gap',min(abs(abs(ev)-.7)));
if ~project, return; end
% A Schur subspace alone gives an orthogonal projection. Recover the oblique
% spectral projector by solving the Sylvester equation for its cross block.
[Q,T]=schur(H,'complex'); pick=abs(diag(T))>.7; k=nnz(pick);
if k==0 || k==N
    P=eye(N)*(k==N);
else
    [Q,T]=ordschur(Q,T,pick);
    X=sylvester(T(1:k,1:k),-T(k+1:N,k+1:N),T(1:k,k+1:N));
    P=Q(:,1:k)*(Q(:,1:k)'+X*Q(:,k+1:N)');
end
assert(norm(imag(P),'fro')<1e-7*max(1,norm(P,'fro')));
P=real(P);
z.proj_defect=max(norm(P*P-P,'fro'),norm(P*H-H*P,'fro'))/max(1,norm(P,'fro'));
assert(z.proj_defect<1e-7);
z.P=P; z.slow_dim=k;
end
