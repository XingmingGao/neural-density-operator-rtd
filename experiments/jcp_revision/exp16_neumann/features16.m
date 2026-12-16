function X=features16(d,U,V,st)
% [states x channels x space]. The potential channel is never re-centered.
[v,muL]=transport_frame(d,U,V);
N=size(v,2);
X=zeros(N,5,d.J+1);
X(:,1,:)=reshape(v.',N,1,[]);
X(:,2,:)=repmat(reshape(d.x_over_L,1,1,[]),N,1,1);
X(:,3,:)=log10(d.F0); X(:,4,:)=repmat(reshape(muL,[],1,1),1,1,d.J+1);
X(:,5,:)=V;
if nargin==4
    X=(X-reshape(st.offset,1,[],1))./reshape(st.scale,1,[],1);
end
assert(all(X(:,1,1)==0) && all(isfinite(X),'all'));
end
