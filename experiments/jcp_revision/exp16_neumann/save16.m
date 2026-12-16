function save16(file,s)
% Only publish complete, readable records; a partial write is never a checkpoint.
tmp=[file '.part.mat'];
save(tmp,'-struct','s','-v7');
[ok,msg]=movefile(tmp,file,'f'); assert(ok,msg);
end
