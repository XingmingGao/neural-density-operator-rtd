function [du,r,net,R] = rtd_step(d,U,n,bc)
% U is the unshifted energy. Only the transport routines change reference.
N=d.J+1; a=d.varepsilon(1)/d.delta_x^2;
assert(all(d.varepsilon==d.varepsilon(1)));
q2=d.q^2;
net=(d.w'*(n-d.NX))/(d.w'*d.NX);
A=a*spdiags(repmat([1 -2 1],N,1),-1:1,N,N);
if bc=="N"
    % Mirrored ghost values implement zero normal derivatives at both ends.
    A(1,2)=2*a; A(N,N-1)=2*a;
    R=a*diff([U(2);U;U(N-1)],2)+q2*(n-d.NX);
    assert(norm(d.w'*A,inf)<1e-11);
    assert(abs(d.w'*R-q2*(d.w'*(n-d.NX)))<1e-10);
    rows=1:N;
else
    assert(bc=="D");
    R=A*U+q2*(n-d.NX);
    rows=2:N-1;
end
B=A-spdiags(q2*n/d.kt,0,N,N);
du=zeros(N,1);
du(rows)=B(rows,rows)\R(rows);
r=norm(du,inf)/(2*d.q);
assert(isfinite(r) && isfinite(net));
end
