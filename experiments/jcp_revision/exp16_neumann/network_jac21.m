function [n,D,raw]=network_jac21(model,d,U,V,st)
% Differentiate the exact five-channel preprocessing and output projection.
N=d.J+1; assert(N==136 && iscolumn(U));
x=features16(d,U,V,st);
[n,raw]=call16(model,x,st); n=n.'; raw=raw.';
module=py.importlib.import_module('nn21');
K=double(module.raw_jacobian(model,py.numpy.array(x)));
assert(isequal(size(K),[N 2*N]) && all(isfinite(K),'all'));
% v_i=U_i-U_1 and mu_L=Ef-U_1, replicated along the device.
D=K(:,1:N)/st.scale(1);
D(:,1)=D(:,1)-sum(D,2)-sum(K(:,N+1:end),2)/st.scale(4);
D=((raw+st.nscale)*st.nstd).*D;
D(raw<=0,:)=0;
assert(all(isfinite(D),'all'));
end
