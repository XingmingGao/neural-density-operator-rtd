function [trial,H,w]=mix17(U,du,H,rule,k)
% All 136 components are unknown under the mirrored Neumann conditions.
f=-du; w=1;
if rule=="half" && k>0, w=.5; end
if any(rule==["aitken" "aa_aitken"]) && ~isempty(H)
    df=f-H.f(:,end); den=df'*df;
    if den>64*eps*max(f'*f,H.f(:,end)'*H.f(:,end)) && isfinite(den)
        t=-(U-H.u(:,end))'*df/den;
        if isfinite(t), w=max(.1,min(1,t)); end
    end
end
trial=U+w*f;
if any(rule==["half","full"]), H=[]; return; end
if isempty(H)
    H=struct('u',U,'f',f); return
end
if rule=="aitken"
    H.u=U; H.f=f; return
end
assert(any(rule==["aa","aa_aitken"]));
H.u=[H.u U]; H.f=[H.f f];
ix=max(1,size(H.u,2)-3):size(H.u,2);
H.u=H.u(:,ix); H.f=H.f(:,ix);
D=diff(H.f,1,2); X=diff(H.u,1,2); G=D'*D;
if trace(G)==0 || ~all(isfinite(G),'all'), H=[]; return; end
g=(G+1e-12*trace(G)*eye(size(G)))\(D'*f);
y=(U-X*g)+w*(f-D*g);
if all(isfinite(y)), trial=y; else, H=[]; end
end
