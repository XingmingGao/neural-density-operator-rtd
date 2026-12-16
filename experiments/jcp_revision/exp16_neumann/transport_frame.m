function [v,muL,muR]=transport_frame(d,U,V)
% Columns are states. Shift BOTH the band edge and reservoir energy reference.
assert(size(U,1)==d.J+1 && all(isfinite(U),'all'));
v=U-U(1,:);
muL=d.E_f-U(1,:);
muR=muL-d.q*V;
assert(all(v(1,:)==0));
end
