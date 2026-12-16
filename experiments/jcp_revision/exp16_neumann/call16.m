function [n,raw]=call16(model,X,st)
assert(size(X,2)==5 && size(X,3)==136 && all(X(:,1,1)==0));
z=double(model.raw(py.numpy.array(X)));
z=reshape(z,size(X,1),136);
raw=expm1(z*st.nstd+st.nmean)*st.nscale;
n=max(0,raw);
n(~isfinite(raw))=NaN;
end
