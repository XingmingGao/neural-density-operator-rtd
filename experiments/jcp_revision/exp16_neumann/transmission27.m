function T=transmission27(d,v,E)
% Left incidence, unit incoming amplitude, constant effective mass.
% On the open real-energy interval the phase convention in rtd_wave has
% unit modulus. Do not evaluate that phase for an evanescent exit channel.
assert(iscolumn(v) && numel(v)==d.J+1 && v(1)==0 && isreal(v) && all(isfinite(v)));
assert(iscolumn(E) && isreal(E) && all(isfinite(E) & E>=0));
T=zeros(size(E));
open=E>0 & E>v(end);
if ~any(open), return; end
e=E(open);
[~,amp2]=rtd_wave(d,v,e,false,false);
T(open)=sqrt((e-v(end))./e).*amp2;
bad=find(~isfinite(T) | T<0 | T>1+1e-8,1);
if ~isempty(bad)
    error('flux27:transmission','Nonphysical transmission at E = %.16g eV: %.16g',...
        E(bad)/d.ev,T(bad));
end
end
