function e=endpoint16(d,U,V)
[v,muL,muR]=transport_frame(d,U,V);
[J,J40]=rtd_current(d,U,V);
gap=abs(J-J40)/max(abs(J),1e-12);
if V==0, gap=abs(J); end
e=struct('U',U,'v',v,'muL',muL,'muR',muR,'V',V,'J',J,'J40',J40,...
    'current_gap',gap,'current_ok',gap<1e-4 && isfinite(J) && (V==0 || J>0));
end
